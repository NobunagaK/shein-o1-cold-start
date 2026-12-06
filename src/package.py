"""Build the selected inference package or the reproducible review source archive."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMMON_CODE = (
    "predict.py",
    "src/__init__.py",
    "src/inference.py",
    "src/features.py",
    "src/history.py",
    "src/models/__init__.py",
)
MODEL_FILES = {
    "xgboost": ("src/models/xgboost_model.py", "xgboost.ubj"),
    "tjepa_resnet": ("src/models/neural_inference.py", "tjepa_resnet.npz"),
}
REVIEW_FILES = (
    "main.py", "predict.py", "README.md", "requirements.txt", "requirements-train.txt",
    "docs/data_and_evaluation.md", "docs/technical_report.md", "docs/run_prediction.md",
    "notebooks/colab_experiments.ipynb",
)
REVIEW_PATTERNS = ("src/*.py", "src/models/*.py", "tests/test_*.py", "configs/*.json")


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


def _clean_notebook(source):
    notebook = json.loads(source.read_text(encoding="utf-8"))
    cells = []
    for index, original in enumerate(notebook["cells"]):
        cell = {
            "cell_type": original["cell_type"], "id": f"cell-{index}",
            "metadata": {}, "source": original["source"],
        }
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)
    # Discard output, attachments, widget state and provider/account metadata.
    clean = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3",
                                    "language": "python"}},
    }
    return (json.dumps(clean, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def package_source(output_zip):
    """Archive the code, configs and reproduction instructions for organizer review."""
    output_zip = Path(output_zip)
    root = PROJECT_ROOT.resolve()
    sources = {root / name for name in REVIEW_FILES}
    for pattern in REVIEW_PATTERNS:
        sources.update(path for path in root.glob(pattern) if not path.name.startswith("."))
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_zip.parent) as tmp:
        staged = Path(tmp) / "review_source.zip"
        with ZipFile(staged, "w") as archive:
            for source in sorted(sources):
                if source.resolve() != source:
                    raise ValueError(f"Review source must be a regular project file: {source}")
                content = _clean_notebook(source) if source.suffix == ".ipynb" else source.read_bytes()
                # Stable timestamps and permissions keep repacks of the same source comparable.
                member = ZipInfo(source.relative_to(root).as_posix())
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                archive.writestr(member, content, compress_type=ZIP_DEFLATED)
        staged.replace(output_zip)
    return output_zip
