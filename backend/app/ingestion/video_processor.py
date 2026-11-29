"""Video processor: scene-change / interval keyframe OCR, audio stream detection, and transcription."""
from __future__ import annotations
import os, subprocess, tempfile, logging, json, cv2
import pytesseract
from PIL import Image
from app.schemas import EvidenceUnit, Modality, BoundingBox, ProcessingWarning
from app.ingestion.base import ModalityProcessor, ProcessorResult, ProcessorUnavailableError
from app.ingestion.audio_processor import AudioProcessor
from app.config import setup_tesseract

logger = logging.getLogger(__name__)

class VideoProcessor(ModalityProcessor):
    name = "video"

    def __init__(self):
        setup_tesseract()

    def process(self, fp: str, doc_id: str) -> ProcessorResult:
        setup_tesseract()
        units: list[EvidenceUnit] = []
        warns: list[ProcessingWarning] = []

        # 1. Process visual track & keyframes
        try:
            vu, vw = self._process_visual(fp, doc_id)
            units.extend(vu)
            warns.extend(vw)
        except Exception as e:
            logger.exception("Video visual processing failed")
            warns.append(ProcessingWarning(code="video_visual_fail", message=f"Video visual processing failed: {e}", severity="error"))

        # 2. Check if video has an audio track
        has_audio = self._has_audio_stream(fp)
        if has_audio:
            try:
                au, aw = self._process_audio(fp, doc_id)
                units.extend(au)
                warns.extend(aw)
            except Exception as e:
                logger.warning("Video audio transcription failed: %s", e)
                warns.append(ProcessingWarning(code="video_asr_fail", message=f"Audio transcription failed: {e}", severity="warning"))
        else:
            warns.append(ProcessingWarning(
                code="video_no_audio",
                message="Video contains no audio stream; processed visual stream only.",
                severity="info"
            ))

        return ProcessorResult(evidence_units=units, warnings=warns)

    def _has_audio_stream(self, fp: str) -> bool:
        """Check if video file has at least one audio stream using ffprobe."""
        try:
            cmd = [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=codec_type",
                "-of", "default=noprint_wrappers=1:nokey=1", fp
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            return bool(r.stdout.strip())
        except Exception:
            return False

    def _process_visual(self, fp: str, did: str) -> tuple[list[EvidenceUnit], list[ProcessingWarning]]:
        cap = cv2.VideoCapture(fp)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {fp}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        units = []
        warns = []

        # Sample frames every 1.5 seconds or on significant scene difference
        sample_step = max(1, int(fps * 1.5))
        prev_gray = None
        prev_ocr_norm = ""
        extracted_steps = []

        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            ts = idx / fps
            h, w = frame.shape[:2]
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))

            is_sample = (idx % sample_step == 0) or (idx == 0)
            is_scene_change = False
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray).mean()
                if diff > 25.0:
                    is_scene_change = True

            if is_sample or is_scene_change:
                # Run OCR on this frame
                try:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb_frame)
                    ocr_raw = pytesseract.image_to_string(pil_img).strip()
                except Exception as e:
                    ocr_raw = ""

                # Normalize OCR text for deduplication
                ocr_norm = " ".join(ocr_raw.split()).lower()
                # If text is substantial and not duplicate of recent frame
                if ocr_norm and ocr_norm != prev_ocr_norm:
                    units.append(EvidenceUnit(
                        document_id=did,
                        modality=Modality.VIDEO,
                        source_type="video_frame_ocr",
                        text=ocr_raw,
                        timestamp_start_ms=int(ts * 1000),
                        timestamp_end_ms=int(ts * 1000),
                        frame_number=idx,
                        bbox=BoundingBox(x0=0, y0=0, x1=w, y1=h, unit="pixels"),
                        extraction_method="opencv+tesseract",
                        extraction_confidence=0.9
                    ))
                    extracted_steps.append(f"At {ts:.1f}s (frame {idx}): {ocr_raw}")
                    prev_ocr_norm = ocr_norm
                elif not units:  # At least record the initial keyframe
                    units.append(EvidenceUnit(
                        document_id=did,
                        modality=Modality.VIDEO,
                        source_type="video_keyframe",
                        text=f"[keyframe {ts:.1f}s frame {idx} {w}x{h}px]",
                        timestamp_start_ms=int(ts * 1000),
                        timestamp_end_ms=int(ts * 1000),
                        frame_number=idx,
                        bbox=BoundingBox(x0=0, y0=0, x1=w, y1=h, unit="pixels"),
                        extraction_method="opencv.keyframe",
                        extraction_confidence=1.0
                    ))

            prev_gray = gray
            idx += 1

        cap.release()

        # If multiple frame OCRs were extracted, create a comprehensive video procedure summary unit
        if extracted_steps:
            summary_text = "Video visual sequence and procedure steps:\n\n" + "\n\n".join(extracted_steps)
            units.append(EvidenceUnit(
                document_id=did,
                modality=Modality.VIDEO,
                source_type="video_visual_summary",
                text=summary_text,
                timestamp_start_ms=0,
                timestamp_end_ms=int((total_frames / fps) * 1000) if total_frames else None,
                frame_number=0,
                bbox=BoundingBox(x0=0, y0=0, x1=w, y1=h, unit="pixels"),
                extraction_method="video.sequence_synthesis",
                extraction_confidence=0.95
            ))

        return units, warns

    def _process_audio(self, fp: str, did: str) -> tuple[list[EvidenceUnit], list[ProcessingWarning]]:
        with tempfile.TemporaryDirectory() as tmp:
            ap = os.path.join(tmp, "audio.wav")
            cmd = ["ffmpeg", "-y", "-i", fp, "-vn", "-ac", "1", "-ar", "16000", "-loglevel", "error", ap]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if r.returncode != 0 or not os.path.exists(ap) or os.path.getsize(ap) < 100:
                return [], [ProcessingWarning(code="video_audio_empty", message="No audio track could be extracted", severity="info")]

            pr = AudioProcessor().process(ap, did)
            for u in pr.evidence_units:
                if u.source_type == "audio_segment":
                    u.source_type = "video_audio_segment"
                elif u.source_type == "audio_full_transcript":
                    u.source_type = "video_full_transcript"
            return pr.evidence_units, pr.warnings
