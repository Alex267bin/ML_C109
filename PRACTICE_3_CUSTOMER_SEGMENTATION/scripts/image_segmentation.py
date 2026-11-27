"""RGB image segmentation using the custom K-Means implementation."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from algorithms import KMeans


def _sample_image(size=192):
    y, x = np.mgrid[0:size, 0:size]
    image = np.zeros((size, size, 3), dtype=np.uint8)
    sky = y < size * .58
    image[sky] = np.column_stack((105 + (y[sky] * .35).astype(np.uint8),
                                  175 + (y[sky] * .25).astype(np.uint8),
                                  np.full(sky.sum(), 220, dtype=np.uint8)))
    hills = y >= size * .56 + 18 * np.sin(x / 22) + 8 * np.sin(x / 8)
    image[hills] = [58, 125, 75]
    foreground = y > size * .75 + 12 * np.sin(x / 17)
    image[foreground] = [35, 85, 52]
    sun = (x - size * .76) ** 2 + (y - size * .2) ** 2 < (size * .07) ** 2
    image[sun] = [255, 218, 95]
    return Image.fromarray(image, mode="RGB")


def load_image(image_path: Path | None, max_size=256):
    if max_size < 1:
        raise ValueError("max_size must be positive")
    if image_path is None:
        image = _sample_image()
    else:
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        image = Image.open(image_path).convert("RGB")
    image.thumbnail((max_size, max_size))
    return image


def segment_image(image_path: Path | None, output_dir: Path, k=5, max_size=256):
    if k < 2:
        raise ValueError("K must be at least 2")
    output_dir.mkdir(parents=True, exist_ok=True)
    original = load_image(image_path, max_size)
    pixels = np.asarray(original, dtype=float)
    height, width, channels = pixels.shape
    vectors = pixels.reshape(-1, channels)
    model = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=100).fit(vectors)
    segmented = np.clip(model.cluster_centers_[model.labels_].reshape(height, width, channels), 0, 255).astype(np.uint8)
    comparison = output_dir / f"comparison_k{k}.png"
    Image.fromarray(segmented, mode="RGB").save(output_dir / f"segmented_k{k}.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(original)
    axes[0].set_title("Original image")
    axes[1].imshow(segmented)
    axes[1].set_title(f"K-Means from scratch (K={k})")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(comparison, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return comparison


def main():
    parser = argparse.ArgumentParser(description="K-Means image segmentation from scratch.")
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-size", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("outputs/segmented_images"))
    args = parser.parse_args()
    print(f"Saved comparison: {segment_image(args.image, args.output, args.k, args.max_size)}")


if __name__ == "__main__":
    main()
