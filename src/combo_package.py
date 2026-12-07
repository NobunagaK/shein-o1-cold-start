"""Export the selected two-component CPU package from fitted component directories."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .package import PROJECT_ROOT


MODEL_ID = "ordinal320_tjepa16"
SCORE_ASSETS = ("features.json", "manifest.json", *(f"threshold_{i}.txt" for i in range(1, 5)))
DECISION_ASSETS = ("features.json", "manifest.json", "tjepa_resnet.npz")


def package_combo(score_model_dir, decision_model_dir, output_zip):
    import numpy as np

    score_dir, decision_dir, output = map(Path, (score_model_dir, decision_model_dir, output_zip))
    score_manifest = json.loads((score_dir / "manifest.json").read_text(encoding="utf-8"))
    if score_manifest != {"model": "ordinal_lightgbm", "num_boost_round": 320}:
        raise ValueError("Expected four ordinal LightGBM models of 320 rounds")
    if json.loads((decision_dir / "manifest.json").read_text(encoding="utf-8"))["model"] != "tjepa_resnet":
        raise ValueError("Expected a T-JEPA decision model")
    with np.load(decision_dir / "tjepa_resnet.npz", allow_pickle=False) as weights:
        actual = json.loads(weights["metadata"].item())["config"]
    selected = json.loads((PROJECT_ROOT / "configs/tjepa_selected.json").read_text(encoding="utf-8"))
    if actual != selected:
        raise ValueError("Expected the six-epoch T-JEPA width-16 decision recipe")

    files = {"predict.py": PROJECT_ROOT / "src/combo_entry.py", "RUN.md": PROJECT_ROOT / "docs/run_combined.md"}
    for name in ("src/__init__.py", "src/models/__init__.py", "src/models/ordinal_model.py",
                 "src/inference.py", "src/features.py", "src/history.py", "src/models/neural_inference.py"):
        files[name] = PROJECT_ROOT / name
    files.update({f"model/score/{n}": score_dir / n for n in SCORE_ASSETS})
    files.update({f"model/decision/{n}": decision_dir / n for n in DECISION_ASSETS})
    files["model/manifest.json"] = PROJECT_ROOT / "configs/final_selection.json"

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "package.zip"
        with ZipFile(staged, "w") as archive:
            for member, source in sorted(files.items()):
                info = ZipInfo(member)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, source.read_bytes(), compress_type=ZIP_DEFLATED)
        staged.replace(output)
    return output
