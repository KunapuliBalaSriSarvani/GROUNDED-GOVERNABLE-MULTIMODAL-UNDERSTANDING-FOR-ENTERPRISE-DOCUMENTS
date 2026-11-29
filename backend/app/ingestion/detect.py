from pathlib import Path; import mimetypes
from app.schemas import Modality
_EXT={".pdf":Modality.PDF,".txt":Modality.TEXT,".md":Modality.TEXT,".csv":Modality.TEXT,
    ".png":Modality.IMAGE,".jpg":Modality.IMAGE,".jpeg":Modality.IMAGE,".webp":Modality.IMAGE,".bmp":Modality.IMAGE,
    ".wav":Modality.AUDIO,".mp3":Modality.AUDIO,".m4a":Modality.AUDIO,".flac":Modality.AUDIO,".ogg":Modality.AUDIO,
    ".docx":Modality.WORD,".xlsx":Modality.SPREADSHEET,".xlsm":Modality.SPREADSHEET,".pptx":Modality.SLIDES,
    ".mp4":Modality.VIDEO,".mov":Modality.VIDEO,".mkv":Modality.VIDEO,".avi":Modality.VIDEO,".webm":Modality.VIDEO}
_MAG={b"%PDF-":Modality.PDF,b"\x89PNG\r\n\x1a\n":Modality.IMAGE,b"\xff\xd8\xff":Modality.IMAGE}
_LEGACY={".doc":".docx",".xls":".xlsx",".ppt":".pptx"}
_ZIP=b"PK\x03\x04"
class UnsupportedFileError(ValueError): pass
def detect_modality(fn,head):
    ext=Path(fn).suffix.lower(); g=_EXT.get(ext)
    if ext in _LEGACY:
        raise UnsupportedFileError(f"{ext} is the old binary Office format. Open it in Office and use Save As "
                                   f"{_LEGACY[ext]}, then upload that file.")
    if g is None: raise UnsupportedFileError(f"Unsupported file type: {ext or 'no extension'}")
    if g in (Modality.WORD,Modality.SPREADSHEET,Modality.SLIDES) and not head.startswith(_ZIP):
        raise UnsupportedFileError(f"{ext} file is not a valid Office document (it may be corrupt or renamed)")
    for sig,mod in _MAG.items():
        if head.startswith(sig) and mod!=g: raise UnsupportedFileError(f"{ext} claims {g.value} but is {mod.value}")
    return g
def mime_for(fn): g,_=mimetypes.guess_type(fn); return g or "application/octet-stream"
