"""Image discovery, loading, and dataset summary."""
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import CLASS_NAMES, VALID_EXTENSIONS


def discover_images(data_dir):
    """Return sorted records containing path and folder-derived class label."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    records = []
    for class_name in CLASS_NAMES:
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Missing class folder: {class_dir}. "
                f"Expected folders: {', '.join(CLASS_NAMES)}"
            )
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
                records.append({"image_path": str(path.resolve()),
                                "image_id": path.name,
                                "true_category": class_name})

    if not records:
        raise ValueError(f"No supported images found under {data_dir}")

    df = pd.DataFrame(records)
    return df


def load_image_batch(paths, image_size):
    """Load RGB images, resize, and return float32 array in [0,255]."""
    images, kept_paths, errors = [], [], []
    for path in paths:
        try:
            with Image.open(path) as im:
                im = im.convert("RGB").resize(
                    (image_size, image_size), Image.Resampling.BILINEAR
                )
                images.append(np.asarray(im, dtype=np.float32))
                kept_paths.append(path)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            errors.append({"image_path": path, "error": str(exc)})

    if not images:
        raise ValueError("No images could be loaded. Check image files.")
    return np.stack(images), kept_paths, errors


def save_dataset_summary(df, output_dir):
    out = Path(output_dir) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    summary = (df.groupby("true_category")
                 .size().reindex(CLASS_NAMES, fill_value=0)
                 .rename("image_count").reset_index())
    summary["percentage"] = 100 * summary["image_count"] / summary["image_count"].sum()
    summary.to_csv(out / "dataset_summary.csv", index=False)
    return summary
