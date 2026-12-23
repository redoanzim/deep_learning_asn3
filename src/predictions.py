"""Generate ImageNet top-1/top-5 predictions for each campus image."""
from pathlib import Path
import numpy as np
import pandas as pd
from tensorflow.keras.applications.imagenet_utils import decode_predictions

from .dataset import load_image_batch


def run_predictions(model_name, classifier, preprocess_fn, image_size,
                    records_df, output_dir, batch_size=16):
    pred_dir = Path(output_dir) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    paths = records_df["image_path"].tolist()
    labels = records_df["true_category"].tolist()
    ids = records_df["image_id"].tolist()

    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        batch_labels = labels[start:start + batch_size]
        batch_ids = ids[start:start + batch_size]

        raw, kept_paths, _ = load_image_batch(batch_paths, image_size)
        # If an image failed to load, align metadata using the successfully loaded paths.
        path_to_idx = {p: i for i, p in enumerate(batch_paths)}
        indices = [path_to_idx[p] for p in kept_paths]
        kept_labels = [batch_labels[i] for i in indices]
        kept_ids = [batch_ids[i] for i in indices]

        x = preprocess_fn(raw.copy())
        probabilities = classifier.predict(x, verbose=0)
        decoded = decode_predictions(probabilities, top=5)

        for image_id, image_path, true_label, predictions in zip(
            kept_ids, kept_paths, kept_labels, decoded
        ):
            row = {
                "image_id": image_id,
                "image_path": image_path,
                "true_category": true_label,
                "model": model_name,
            }
            for rank, (class_id, class_name, score) in enumerate(predictions, start=1):
                row[f"top{rank}_class_id"] = class_id
                row[f"top{rank}_imagenet_label"] = class_name
                row[f"top{rank}_score"] = float(score)
            rows.append(row)

    result = pd.DataFrame(rows)
    result.to_csv(pred_dir / f"{model_name.lower()}_top5_predictions.csv", index=False)
    return result
