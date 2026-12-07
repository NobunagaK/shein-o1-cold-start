"""Build the selected inference package or the reproducible review source archive."""

import csv
import io
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo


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
    "docs/run_combined.md", "docs/data_and_evaluation.md", "docs/technical_report.md", "docs/run_prediction.md", "docs/run_ordinal_prediction.md",
    "notebooks/colab_experiments.ipynb",
)
REVIEW_PATTERNS = ("src/*.py", "src/models/*.py", "tests/test_*.py", "configs/*.json")


def package_model(model_dir, output_zip):
    """Package one trained model and return the ZIP path."""
    model_dir = Path(model_dir)
    output_zip = Path(output_zip)
    manifest = model_dir / "manifest.json"
    model = json.loads(manifest.read_text(encoding="utf-8"))["model"]
    if model == "ordinal320_tjepa16":
        from .combo_package import package_combo
        return package_combo(model_dir / "score", model_dir / "decision", output_zip)
    if model == "ordinal_lightgbm":
        return _package_ordinal_model(model_dir, output_zip)
    if model not in MODEL_FILES:
        raise ValueError(f"Unknown model in manifest: {model!r}")

    model_code, weight = MODEL_FILES[model]
    recipe_note = None
    if model == "tjepa_resnet":
        import numpy as np

        with np.load(model_dir / weight, allow_pickle=False) as weights:
            config = json.loads(weights["metadata"].item())["config"]
        if config.get("pretrain_epochs") == 0:
            recipe_note = (f"\n本包使用无 JEPA 预训练的字段编码器与表格 ResNet。编码器从随机权重开始，"
                           f"字段嵌入宽度为 {config['embedding_dim']}。分类头监督训练 {config['resnet_epochs']} 轮，"
                           f"编码器与分类头共同监督微调 {config['finetune_epochs']} 轮。\n").encode("utf-8")
    files = [(PROJECT_ROOT / name, name) for name in (*COMMON_CODE, model_code)]
    files.append((PROJECT_ROOT / "docs" / "run_prediction.md", "RUN.md"))
    for name in ("manifest.json", "features.json", weight):
        files.append((model_dir / name, "model/" + name))
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_zip.parent) as tmp:
        staged = Path(tmp) / "submission.zip"
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for source, member in files:
                if recipe_note is None:
                    archive.write(source, member)
                else:
                    # Keep the released model package identical across checkouts and file timestamps.
                    info = ZipInfo(member)
                    info.create_system = 3
                    info.external_attr = 0o100644 << 16
                    content = source.read_bytes()
                    archive.writestr(info, content + recipe_note if member == "RUN.md" else content,
                                     compress_type=ZIP_DEFLATED)
        staged.replace(output_zip)
    return output_zip


def _package_ordinal_model(model_dir, output_zip):
    """Ship the same ordinal implementation as the experiment, with four fitted boosters."""
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    files = [(PROJECT_ROOT / "src/ordinal_entry.py", "predict.py")]
    for name in ("src/__init__.py", "src/models/__init__.py", "src/models/ordinal_model.py"):
        files.append((PROJECT_ROOT / name, name))
    weights = [f"threshold_{n}.txt" for n in range(1, 5)]
    for name in ("manifest.json", "features.json", *weights):
        files.append((model_dir / name, "model/" + name))
    files.append((PROJECT_ROOT / "docs/run_ordinal_prediction.md", "RUN.md"))
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_zip.parent) as tmp:
        staged = Path(tmp) / "team_pkg.zip"
        with ZipFile(staged, "w") as archive:
            for source, name in files:
                member = ZipInfo(name)
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                content = source.read_bytes()
                if name == "RUN.md" and manifest.get("num_boost_round") == 320:
                    content += ("\n本包每个阈值使用 320 轮，共 1,280 棵树。"
                                "项目原开发折锁定 400 轮，最终在回看 B05 后指定采用 320 轮。\n").encode("utf-8")
                archive.writestr(member, content, compress_type=ZIP_DEFLATED)
        staged.replace(output_zip)
    return output_zip


def package_capacities(summary_path, output_zip):
    """Bundle the five completed full-data T-JEPA fits for download."""
    return _package_capacity_family(summary_path, output_zip, "tjepa_resnet")


def package_tree_capacities(summary_path, output_zip):
    """Bundle the five CPU XGBoost fits with their actual tree counts."""
    return _package_capacity_family(summary_path, output_zip, "xgboost")


def _package_capacity_family(summary_path, output_zip, family):
    from .tune import _writer_lock

    if family == "tjepa_resnet":
        from .capacity import ASSETS, COLUMNS, SIZES

        column = config_key = "embedding_dim"
        group = "width"
        runs = {n: Path(name) / family / "full" for n, name in SIZES.items()}
    else:
        from .tree_capacity import ASSETS, COLUMNS, ROUNDS

        column, config_key, group = "rounds", "num_boost_round", "round"
        runs = {n: Path(f"round_{n}") for n in ROUNDS}

    summary_path = Path(summary_path)
    root = summary_path.parent.resolve()
    summary = root / summary_path.name
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    # Neural fits update runs within their folder; tree training swaps the whole
    # folder. Take the same lock as the producer so the bundle sees one snapshot.
    lock_dir = root if family == "tjepa_resnet" else root.parent
    with _writer_lock(lock_dir), TemporaryDirectory(dir=output_zip.parent) as tmp:
        target = output_zip.resolve()
        if summary.is_symlink() or not summary.is_file() or target == summary:
            raise ValueError("Expected a regular capacity summary distinct from the output ZIP")
        contents = summary.read_bytes()
        reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
        rows = list(reader)
        if tuple(reader.fieldnames or ()) != COLUMNS or len(rows) != len(runs):
            raise ValueError("Expected a complete five-model capacity summary")
        by_size = {row[column]: row for row in rows}
        if set(by_size) != {str(size) for size in runs}:
            raise ValueError("Capacity summary must contain each supported size exactly once")

        staged = Path(tmp) / "capacities.zip"
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for size, relative_run in runs.items():
                row = by_size[str(size)]
                if row["status"] != "ok" or row.get("error", "") != "" or None in row:
                    raise ValueError(f"Invalid or incomplete capacity row for {group} {size}")
                if family == "tjepa_resnet" and row["name"] != relative_run.parts[0]:
                    raise ValueError(f"Unexpected neural candidate for width {size}")
                # The trainer produces this relative directory; never open an arbitrary
                # path from the CSV or follow symlinks in the selected run.
                run = root / relative_run
                model_dir = run / "model"
                if row["model_dir"] != model_dir.relative_to(root).as_posix():
                    raise ValueError(f"Unexpected model directory for {group} {size}")
                for name in ASSETS:
                    source = run / name
                    if source.resolve() != source or not source.is_file() or source == target:
                        raise ValueError(f"Expected a regular capacity artifact: {name} at {group} {size}")
                config = json.loads((run / "config.json").read_text(encoding="utf-8"))
                manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
                if config.get(config_key) != size or manifest.get("model") != family:
                    raise ValueError(f"Model/config mismatch for {group} {size}")
                if family == "xgboost":
                    measured = json.loads((run / "training_metrics.json").read_text(encoding="utf-8"))
                    keys = ("rounds", "trees", "leaves", "splits")
                    if (any(measured[k] != int(row[k]) for k in keys) or measured["trees"] != 5 * size
                            or measured["splits"] < 0 or measured["leaves"] != measured["trees"] + measured["splits"]):
                        raise ValueError(f"Tree counts disagree for round {size}")
                prefix = f"{group}_{size}/"
                team_zip = package_model(model_dir, Path(tmp) / "team_pkg.zip")
                archive.write(team_zip, prefix + "team_pkg.zip", compress_type=ZIP_STORED)
                for name in ("config.json", "training_metrics.json"):
                    archive.write(run / name, prefix + name)
            archive.writestr("summary.csv", contents)
        staged.replace(output_zip)
    return output_zip


def package_capacity_collection(neural_bundle, tree_bundle, output_zip):
    """Combine two complete capacity archives, keeping each team package directly accessible."""
    from .capacity import SIZES
    from .tree_capacity import ROUNDS

    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    families = (
        ("tjepa_resnet", Path(neural_bundle), [f"width_{n}" for n in SIZES]),
        ("xgboost", Path(tree_bundle), [f"round_{n}" for n in ROUNDS]),
    )
    with TemporaryDirectory(dir=output_zip.parent) as tmp:
        staged = Path(tmp) / "collection.zip"
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for family, path, groups in families:
                if path.resolve() == output_zip.resolve():
                    raise ValueError("Collection ZIP must be distinct from its input bundles")
                expected = {"summary.csv"} | {
                    group + "/" + name for group in groups
                    for name in ("config.json", "training_metrics.json", "team_pkg.zip")
                }
                with ZipFile(path) as source:
                    names = source.namelist()
                    if len(names) != len(expected) or set(names) != expected:
                        raise ValueError(f"Incomplete or unexpected members in the {family} capacity bundle")
                    for name in sorted(expected):
                        member = ZipInfo(f"{family}/{name}")
                        member.compress_type = ZIP_STORED if name.endswith(".zip") else ZIP_DEFLATED
                        with source.open(name) as reader, archive.open(member, "w") as writer:
                            shutil.copyfileobj(reader, writer)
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
