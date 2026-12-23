"""PCA, t-SNE, and UMAP embedding plots for CNN feature vectors."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

from .config import CLASS_NAMES


def _plot_embedding(embedding, labels, title, output_path):
    plt.figure(figsize=(9, 7))
    labels = np.asarray(labels)
    for class_name in CLASS_NAMES:
        mask = labels == class_name
        if np.any(mask):
            plt.scatter(
                embedding[mask, 0], embedding[mask, 1],
                label=class_name, alpha=0.8, s=45
            )
    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def create_embeddings(model_name, features, labels, output_dir, seed=42):
    plot_dir = Path(output_dir) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    n_samples = features.shape[0]

    if n_samples < 3:
        print(f"[WARN] {model_name}: at least 3 images are needed for 2D embeddings.")
        return {}

    # Scaling is applied to feature dimensions before the three projections.
    x = StandardScaler().fit_transform(features)

    outputs = {}
    pca = PCA(n_components=2, random_state=seed)
    pca_embedding = pca.fit_transform(x)
    pca_path = plot_dir / f"{model_name.lower()}_pca.png"
    _plot_embedding(pca_embedding, labels, f"{model_name} - PCA", pca_path)
    outputs["pca_variance_1"] = float(pca.explained_variance_ratio_[0])
    outputs["pca_variance_2"] = float(pca.explained_variance_ratio_[1])
    outputs["pca_variance_total"] = float(pca.explained_variance_ratio_.sum())

    # Perplexity must be smaller than the number of samples.
    perplexity = min(30, max(1, (n_samples - 1) // 3))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    )
    tsne_embedding = tsne.fit_transform(x)
    tsne_path = plot_dir / f"{model_name.lower()}_tsne.png"
    _plot_embedding(tsne_embedding, labels, f"{model_name} - t-SNE", tsne_path)
    outputs["tsne_perplexity"] = perplexity

    n_neighbors = min(15, n_samples - 1)
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="euclidean",
        random_state=seed,
    )
    umap_embedding = reducer.fit_transform(x)
    umap_path = plot_dir / f"{model_name.lower()}_umap.png"
    _plot_embedding(umap_embedding, labels, f"{model_name} - UMAP", umap_path)
    outputs["umap_n_neighbors"] = n_neighbors
    outputs["umap_min_dist"] = 0.1

    return outputs
