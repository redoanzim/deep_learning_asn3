# Campus Waste Classification with ImageNet-pretrained CNNs

## 1. Dataset layout

Put images into one folder per ground-truth campus category:

```text
dataset/
  plastic/
  paper_cardboard/
  food_organic/
  metal_glass/
  general_nonrecyclable/
```

Supported image formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
Use the exact folder names above. The folder name is used as the ground-truth
campus category. Keep original images; do not place augmented copies in the
same dataset unless you explicitly document them.

## 2. Environment setup

Python 3.10 or 3.11 is recommended. Create and activate a virtual environment,
then run:

```bash
pip install -r requirements.txt
```

## 3. Run

From the project root:

```bash
python -m src.main --data_dir dataset --output_dir results
```

Optional arguments:

```bash
python -m src.main --data_dir dataset --output_dir results --batch_size 16 --seed 42
```

The first run downloads ImageNet weights, so an internet connection is needed.
A GPU is helpful but not required. Running ten CNNs can take substantial time.

## 4. Models

The pipeline evaluates VGG16, VGG19, ResNet50, ResNet101V2, InceptionV3,
Xception, MobileNet, MobileNetV2, DenseNet121, and EfficientNetB0.

For each architecture:
- ImageNet top-1 and top-5 labels/scores are saved.
- Feature vectors are extracted using the global-average-pooled output of
  the final convolutional feature maps (`include_top=False`, `pooling="avg"`).
- PCA, t-SNE, and UMAP plots are generated from those features.

## 5. Output files

```text
results/
  predictions/
    <model>_top5_predictions.csv
  features/
    <model>_features.npz
  plots/
    <model>_pca.png
    <model>_tsne.png
    <model>_umap.png
  tables/
    dataset_summary.csv
    model_run_summary.csv
```

Each prediction CSV contains the true campus folder label and the five
highest-scoring ImageNet labels. **ImageNet labels are not the campus waste
classes.** The code therefore does not claim ordinary ImageNet top-1/top-5
accuracy against the five campus labels. A label such as "water bottle"
may describe the object but does not by itself decide its waste-disposal
category. If you later create a defensible, documented mapping from
ImageNet labels to campus classes, evaluate that mapping separately.

## 6. Dataset and interpretation cautions

- The assignment minimum of five images per class is suitable only for a
  small demonstration, not a reliable generalization estimate.
- Do not split or augment images for this zero-shot ImageNet prediction task.
- Embedding plots are exploratory. Visual separation is not classification
  accuracy.
- t-SNE and UMAP settings are recorded in the run summary.
- Inspect images that fail to load and ensure category folders are correct.
