"""Aggregate run metadata without misreporting ImageNet labels as waste classes."""
from pathlib import Path
import pandas as pd


def save_run_summary(rows, output_dir):
    out = Path(output_dir) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "model_run_summary.csv", index=False)
    return df
