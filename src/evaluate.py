"""Run the unmodified SHEIN O1 scorer on one validation fold."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def evaluate(official_dir, prediction_path, train, items, truth, output_dir):
    """Return the official report and save it under output_dir/official_report.txt."""
    script = (Path(official_dir) / "evaluate.py").resolve(strict=True)
    prediction = Path(prediction_path).resolve(strict=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    validation_ids = items["item_id"]
    truth_ids = truth["item_id"]
    if (not validation_ids.is_unique or not truth_ids.is_unique
            or set(validation_ids) != set(truth_ids) or validation_ids.empty):
        raise ValueError("Validation features and truth must cover the same unique item IDs.")

    # The scorer uses these shops to identify the cold-start pool. Passing the
    # full official train.csv here would make validation shops appear warm.
    with TemporaryDirectory(dir=output) as tmp:
        fold = Path(tmp).resolve()
        train[["shop_id"]].drop_duplicates().to_csv(fold / "train.csv", index=False)
        items.drop(columns=["tier"], errors="ignore").to_csv(fold / "items.csv", index=False)
        truth[["item_id", "tier"]].to_csv(fold / "truth.csv", index=False)
        command = [
            sys.executable, str(script), "--train", str(fold / "train.csv"),
            "--items", str(fold / "items.csv"), "--truth", str(fold / "truth.csv"),
            "--pred", str(prediction),
        ]
        result = subprocess.run(command, cwd=fold, capture_output=True, encoding="utf-8")
        if result.returncode:
            raise ValueError(f"Official evaluation failed:\n{result.stdout}{result.stderr}")
        report = fold / "official_report.txt"
        report.write_text(result.stdout, encoding="utf-8")
        report.replace(output / report.name)
    return result.stdout
