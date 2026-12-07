"""Package the five full-data checkpoints of each supervised research control."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
CODE = (
    "src/__init__.py", "src/features.py", "src/history.py", "src/inference.py",
    "src/control_predict.py", "src/models/__init__.py", "src/models/control_mlp.py",
    "src/models/control_ft.py", "src/models/neural_inference.py", "src/models/tjepa.py",
    "src/models/tabular_resnet.py",
)
ASSETS = ("config.json", "feature_schema.json", "neural_schema.json", "weights.pt")
RUN = """# MLP 与 FT-Transformer 研究对照

解压本包后，十份模型位于 `models/{mlp,ft_transformer}/tier_1` 至 `tier_5`。
每份都包含 B01–B05 全量训练的权重、建模配置及两层预处理字典。特征字典含训练折统计，
须遵守赛事资料的使用范围。本包用于团队研究，依赖 PyTorch。赛事离线提交使用单独的
`team_pkg.zip`。

复算环境为 Python 3.12、NumPy 1.26.4、pandas 2.2.3、scikit-learn 1.5.2、
SciPy 1.13.1 和 CPU 版 PyTorch 2.9.1。使用官方数据目录预测。入口优先读
`test.csv`，本地解压目录中则读 `test_public.csv`，同时使用随包提供的历史快照。

```bash
python -m src.control_predict --model-dir models/mlp/tier_1 --data-dir data/official --out outputs/mlp_tier_1.csv
python -m src.control_predict --model-dir models/ft_transformer/tier_5 --data-dir data/official --out outputs/ft_tier_5.csv
```

`manifest.json` 列出每档资产的 SHA-256。单个档位即可运行，保留根目录中的 `src/`。
"""


def _write(archive, name, data):
    member = ZipInfo(name)
    member.create_system = 3
    member.external_attr = 0o100644 << 16
    archive.writestr(member, data, compress_type=ZIP_DEFLATED)


def package_models(study_dir, output_zip):
    """Build a standalone CPU research archive using full-data runs only."""
    study_dir = Path(study_dir)
    output = Path(output_zip)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "controls.zip"
        with ZipFile(staged, "w") as archive:
            _write(archive, "RUN.md", RUN.encode("utf-8"))
            for name in CODE:
                _write(archive, name, (ROOT / name).read_bytes())
            for family in ("mlp", "ft_transformer"):
                for tier in range(1, 6):
                    run = study_dir / family / f"tier_{tier}" / "full"
                    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
                    receipt = json.loads((run / "receipt.json").read_text(encoding="utf-8"))
                    if ((config["model"], config["tier"]) != (family, tier)
                            or receipt["signature"]["config"] != config
                            or receipt["fold"] != "full"):
                        raise ValueError(f"Unmatched full-data checkpoint in {run}")
                    folder = f"models/{family}/tier_{tier}"
                    hashes = {}
                    for name in ASSETS:
                        content = (run / name).read_bytes()
                        hashes[name] = hashlib.sha256(content).hexdigest()
                        if hashes[name] != receipt["sha256"][name]:
                            raise ValueError(f"Research asset failed checksum verification: {run / name}")
                        _write(archive, f"{folder}/{name}", content)
                    manifest.append({"model": family, "tier": tier, "folder": folder, "sha256": hashes,
                                     "parameters": receipt["trainable_parameters"],
                                     "training_rows": receipt["training_rows"]})
            content = json.dumps({"format_version": 1, "models": manifest}, indent=2)
            _write(archive, "manifest.json", (content + "\n").encode("utf-8"))
        staged.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(package_models(args.study_dir, args.out))


if __name__ == "__main__":
    main()
