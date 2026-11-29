from pathlib import Path; import mimetypes
from app.schemas import Modality
_EXT={".pdf":Modality.PDF,".txt":Modality.TEXT,".md":Modality.TEXT,".csv":Modality.TEXT,
    ".png":Modality.IMAGE,".jpg":Modality.IMAGE,".jpeg":Modality.IMAGE,".webp":Modality.IMAGE,".bmp":Modality.IMAGE,
    ".wav":Modality.AUDIO,".mp3":Modality.AUDIO,".m4a":Modality.AUDIO,".flac":Modality.AUDIO,".ogg":Modality.AUDIO,
    ".mp4":Modality.VIDEO,".mov":Modality.VIDEO,".mkv":Modality.VIDEO,".avi":Modality.VIDEO,".webm":Modality.VIDEO}
_MAG={b"%PDF-":Modality.PDF,b"\x89PNG\r\n\x1a\n":Modality.IMAGE,b"\xff\xd8\xff":Modality.IMAGE}
class UnsupportedFileError(ValueError): pass
def detect_modality(fn,head):
    ext=Path(fn).suffix.lower(); g=_EXT.get(ext)
    if g is None: raise UnsupportedFileError(f"Unsupported: {ext}")
    for sig,mod in _MAG.items():
        if head.startswith(sig) and mod!=g: raise UnsupportedFileError(f"{ext} claims {g.value} but is {mod.value}")
    return g
def mime_for(fn): g,_=mimetypes.guess_type(fn); return g or "application/octet-stream"
