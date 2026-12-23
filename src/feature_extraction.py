"""Extract and save pooled convolutional feature vectors."""
from pathlib import Path
import numpy as np

from .dataset import load_image_batch


def extract_features(model_name, feature_model, preprocess_fn, image_size,
                     records_df, output_dir, batch_size=16):
    feature_dir = Path(output_dir) / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)

    all_features, all_paths, all_labels, all_ids = [], [], [], []
    paths = records_df["image_path"].tolist()
    path_to_record = {
        row.image_path: (row.true_category, row.image_id)
        for row in records_df.itertuples(index=False)
    }

    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        raw, kept_paths, _ = load_image_batch(batch_paths, image_size)
        x = preprocess_fn(raw.copy())
        feats = feature_model.predict(x, verbose=0)
        all_features.append(feats)

        for path in kept_paths:
            label, image_id = path_to_record[path]
            all_paths.append(path)
            all_labels.append(label)
            all_ids.append(image_id)

    features = np.concatenate(all_features, axis=0)
    save_path = feature_dir / f"{model_name.lower()}_features.npz"
    np.savez_compressed(
        save_path,
        features=features,
        image_paths=np.asarray(all_paths),
        image_ids=np.asarray(all_ids),
        labels=np.asarray(all_labels),
        model_name=np.asarray(model_name),
    )
    return features, all_paths, all_labels, all_ids
