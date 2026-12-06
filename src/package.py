"""Build a submission ZIP with the selected model's inference files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMMON_CODE = (
    "predict.py",
    "src/__init__.py",
    "src/inference.py",
    "src/features.py",
    "src/models/__init__.py",
)
MODEL_FILES = {
    "xgboost": ("src/models/xgboost_model.py", "xgboost.ubj"),
    "tjepa_resnet": ("src/models/neural_inference.py", "tjepa_resnet.npz"),
}


def package_model(model_dir, output_zip):
    """Package one trained model and return the ZIP path."""
    model_dir = Path(model_dir)
    output_zip = Path(output_zip)
    manifest = model_dir / "manifest.json"
    model = json.loads(manifest.read_text(encoding="utf-8"))["model"]
    if model not in MODEL_FILES:
        raise ValueError(f"Unknown model in manifest: {model!r}")

    model_code, weight = MODEL_FILES[model]
    files = [(PROJECT_ROOT / name, name) for name in (*COMMON_CODE, model_code)]
    files.append((PROJECT_ROOT / "docs" / "run_prediction.md", "RUN.md"))
    for name in ("manifest.json", "features.json", weight):
        files.append((model_dir / name, "model/" + name))
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_zip.parent) as tmp:
        staged = Path(tmp) / "submission.zip"
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for source, member in files:
                archive.write(source, member)
        staged.replace(output_zip)
    return output_zip
