"""Download the optional semantic models (about 125 MB, CPU-only ONNX) into backend/models/.

    python scripts/fetch_models.py            # both models
    MMQA_MODEL_DIR=/data/models python scripts/fetch_models.py

Sources (Hugging Face, Apache-2.0 / MIT):
  Xenova/bge-small-en-v1.5      -> models/bge-small-en-v1.5      (dense retrieval, 384-d)
  Xenova/nli-deberta-v3-xsmall  -> models/nli-deberta-v3-xsmall  (entailment / contradiction check)
"""
import os, shutil, sys
from pathlib import Path

MODELS = {"bge-small-en-v1.5": "Xenova/bge-small-en-v1.5", "nli-deberta-v3-xsmall": "Xenova/nli-deberta-v3-xsmall"}
FILES = ["config.json", "tokenizer.json", "onnx/model_quantized.onnx"]


def main() -> int:
    from huggingface_hub import hf_hub_download
    root = Path(os.environ.get("MMQA_MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
    ok = True
    for name, repo in MODELS.items():
        dest = root / name
        for f in FILES:
            target = dest / f
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy(hf_hub_download(repo, f), target)
                print(f"fetched {repo}/{f}")
            except Exception as e:   # the app still runs without these models
                ok = False
                print(f"could not fetch {repo}/{f}: {e}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
