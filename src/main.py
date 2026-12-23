"""Run the complete campus waste ImageNet baseline experiment."""
import argparse
from pathlib import Path
import random
import numpy as np
import tensorflow as tf

from .config import MODEL_CONFIGS
from .dataset import discover_images, save_dataset_summary
from .models import build_models
from .predictions import run_predictions
from .feature_extraction import extract_features
from .visualization import create_embeddings
from .evaluation import save_run_summary


def parse_args():
    parser = argparse.ArgumentParser(description="Campus waste CNN baseline")
    parser.add_argument("--data_dir", default="dataset", help="Root dataset directory")
    parser.add_argument("--output_dir", default="results", help="Output directory")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    output_dir = Path(args.output_dir)
    for sub in ["predictions", "features", "plots", "tables"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    records = discover_images(args.data_dir)
    summary = save_dataset_summary(records, output_dir)
    print("\nDataset summary:")
    print(summary.to_string(index=False))
    print(f"\nTotal images discovered: {len(records)}")

    run_rows = []
    for model_name, config in MODEL_CONFIGS.items():
        print(f"\n{'=' * 70}\nRunning {model_name}\n{'=' * 70}")
        classifier, feature_model = build_models(model_name, config)

        pred_df = run_predictions(
            model_name, classifier, config["preprocess"], config["size"],
            records, output_dir, args.batch_size
        )
        features, paths, labels, ids = extract_features(
            model_name, feature_model, config["preprocess"], config["size"],
            records, output_dir, args.batch_size
        )
        embedding_info = create_embeddings(
            model_name, features, labels, output_dir, args.seed
        )

        row = {
            "model": model_name,
            "number_of_images_predicted": len(pred_df),
            "feature_dimension": int(features.shape[1]),
            "feature_layer": "final convolutional feature maps + global average pooling",
            "input_size": config["size"],
            "prediction_note": "ImageNet labels; not direct campus waste-class accuracy",
        }
        row.update(embedding_info)
        run_rows.append(row)

        del classifier, feature_model
        tf.keras.backend.clear_session()

    run_summary = save_run_summary(run_rows, output_dir)
    print("\nCompleted. Model run summary:")
    print(run_summary.to_string(index=False))
    print(f"\nAll results saved under: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
