"""Audio processor: WAV decoding, format/channel detection, faster-whisper transcription with timestamps."""
from __future__ import annotations
import math, logging, os, shutil, wave, subprocess
import numpy as np
from app.schemas import EvidenceUnit, Modality, ProcessingWarning
from app.ingestion.base import ModalityProcessor, ProcessorResult, ProcessorUnavailableError
from app.config import WHISPER_MODEL

logger = logging.getLogger(__name__)
_model = None

def _get_model():
    global _model
    if _model is None:
        try:
            from faster_whisper import WhisperModel
            _model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
            logger.info("Whisper model '%s' loaded successfully", WHISPER_MODEL)
        except Exception as e:
            raise ProcessorUnavailableError(
                f"Speech-to-text model could not be loaded. Ensure faster-whisper and model weights are accessible. "
                f"Error: {e}"
            ) from e
    return _model

SAMPLE_RATE = 16000


def decode_audio(fp: str) -> np.ndarray:
    """Audio as 16 kHz mono float32, decoded by FFmpeg (or Python's wave module for plain WAV).

    faster-whisper's own decoder calls PyAV with an argument that PyAV 16+ no longer accepts, which made every
    transcription fail; decoding here avoids PyAV entirely.
    """
    exe = shutil.which("ffmpeg")
    if exe:
        r = subprocess.run([exe, "-nostdin", "-v", "error", "-i", fp, "-f", "s16le", "-ac", "1",
                            "-ar", str(SAMPLE_RATE), "-"], capture_output=True, timeout=1800)
        if r.returncode == 0 and r.stdout:
            return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        logger.warning("ffmpeg could not decode %s: %s", fp, r.stderr.decode(errors="ignore")[:300])
    with wave.open(fp, "rb") as w:                      # PCM WAV without FFmpeg
        width, ch, rate = w.getsampwidth(), w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise RuntimeError("This audio format needs FFmpeg to be installed (only 16-bit WAV can be read without it).")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != SAMPLE_RATE and len(x):
        n = int(len(x) * SAMPLE_RATE / rate)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


class AudioProcessor(ModalityProcessor):
    name = "audio"

    def process(self, fp: str, doc_id: str) -> ProcessorResult:
        warns: list[ProcessingWarning] = []
        units: list[EvidenceUnit] = []

        # 1. Inspect audio metadata (duration, sample rate, channels)
        meta = self._get_audio_metadata(fp)
        meta_str = f"Duration: {meta.get('duration_s', 0):.1f}s, Sample Rate: {meta.get('sample_rate', 0)}Hz, Channels: {meta.get('channels', 0)}"
        warns.append(ProcessingWarning(code="audio_meta", message=meta_str, severity="info"))

        # 2. Check duration
        if meta.get("duration_s", 0) <= 0.1:
            raise RuntimeError(f"Audio file has zero or unreadable duration: {meta_str}")

        # 3. Transcribe with Whisper
        model = _get_model()
        try:
            audio = decode_audio(fp)
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"The audio could not be decoded ({type(e).__name__}). It may be corrupt.") from e
        try:
            # First try with voice-activity detection (Silero VAD, runs on onnxruntime)
            try:
                segs, info = model.transcribe(audio, word_timestamps=False, vad_filter=True)
                seg_list = list(segs)
            except Exception as vad_err:
                # VAD needs onnxruntime, which can fail to load on some Windows set-ups; transcribe without it
                logger.warning("Voice-activity detection unavailable (%s); transcribing without it", vad_err)
                warns.append(ProcessingWarning(code="vad_unavailable", severity="info",
                                               message="Voice-activity detection unavailable; transcribed the whole file"))
                seg_list, info = [], None
            # If VAD filtered everything (or failed), transcribe without VAD in case speech was low volume
            if not seg_list:
                segs, info = model.transcribe(audio, word_timestamps=False, vad_filter=False)
                seg_list = list(segs)
        except Exception as e:
            logger.exception("Whisper transcription failed on %s", fp)
            raise RuntimeError(f"Audio transcription decoding failed: {type(e).__name__}: {e}") from e
        # Whisper's own no-speech test: a segment it rates as probably silence/noise and decodes with low
        # confidence is not speech (it would otherwise invent words for tones and background noise).
        seg_list = [sg for sg in seg_list
                    if not (getattr(sg, "no_speech_prob", 0) > 0.6 and getattr(sg, "avg_logprob", 0) < -1.0)]

        if info and getattr(info, "language_probability", 1.0) < 0.4:
            warns.append(ProcessingWarning(
                code="low_lang_conf",
                message=f"Language detected as '{getattr(info, 'language', 'unknown')}' with low confidence ({info.language_probability:.2f})",
                severity="warning"
            ))

        full_text_parts = []
        for seg in seg_list:
            t = seg.text.strip()
            if not t:
                continue
            conf = max(0.0, min(1.0, math.exp(seg.avg_logprob))) if getattr(seg, "avg_logprob", None) else 0.8
            start_ms = int(seg.start * 1000)
            end_ms = int(seg.end * 1000)
            units.append(EvidenceUnit(
                document_id=doc_id,
                modality=Modality.AUDIO,
                source_type="audio_segment",
                text=t,
                timestamp_start_ms=start_ms,
                timestamp_end_ms=end_ms,
                extraction_method=f"faster_whisper.{WHISPER_MODEL}",
                extraction_confidence=round(conf, 3)
            ))
            full_text_parts.append(t)

        if not units:
            # File decoded, but contains no speech (e.g. pure tone, silence, noise)
            raise RuntimeError(
                f"Audio decoded successfully ({meta_str}), but contains no recognizable speech or spoken words. "
                f"Ensure the audio contains audible spoken language."
            )

        # Full transcript unit for document-level retrieval
        full_transcript = " ".join(full_text_parts)
        units.append(EvidenceUnit(
            document_id=doc_id,
            modality=Modality.AUDIO,
            source_type="audio_full_transcript",
            text=full_transcript,
            timestamp_start_ms=units[0].timestamp_start_ms,
            timestamp_end_ms=units[-1].timestamp_end_ms,
            extraction_method=f"faster_whisper.{WHISPER_MODEL}.full",
            extraction_confidence=0.85
        ))

        return ProcessorResult(evidence_units=units, warnings=warns)

    def _get_audio_metadata(self, fp: str) -> dict:
        """Extract duration, sample rate, channels via wave or ffprobe."""
        # Try wave module first (for standard WAV)
        try:
            with wave.open(fp, "rb") as w:
                channels = w.getnchannels()
                rate = w.getframerate()
                frames = w.getnframes()
                dur = frames / float(rate) if rate else 0
                return {"channels": channels, "sample_rate": rate, "duration_s": dur}
        except Exception:
            pass

        # Fallback to ffprobe
        try:
            cmd = [
                "ffprobe", "-v", "error", "-show_entries",
                "stream=channels,sample_rate,duration", "-of", "json", fp
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if r.returncode == 0:
                import json
                data = json.loads(r.stdout)
                streams = data.get("streams", [])
                if streams:
                    s = streams[0]
                    return {
                        "channels": int(s.get("channels", 1)),
                        "sample_rate": int(s.get("sample_rate", 16000)),
                        "duration_s": float(s.get("duration", 0))
                    }
        except Exception:
            pass

        return {"channels": 1, "sample_rate": 16000, "duration_s": 0}
