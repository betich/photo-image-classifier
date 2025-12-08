"""Visualization script for regression-based classifiers."""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import mean_squared_error, r2_score

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from classifiers.cnn_finetuned_classifier import CNNRegressionHybrid
from classifiers.regression_exif_classifier import RegressionEXIFClassifier
from config import CLASS_NAMES, IMG_SIZE, INPUT_SHAPE, MODEL_DIR, NUM_CLASSES


def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """Load and preprocess an image."""
    img = Image.open(image_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    img_array = np.array(img, dtype=np.float32) / 255.0
    return img_array


def collect_test_images(test_dir: str = None) -> Dict[str, str]:
    """Collect test images from directory.

    Returns:
        Dict mapping image_path to true_label
    """
    if test_dir is None:
        from config import RAW_DATA_DIR

        test_dir = RAW_DATA_DIR

    test_images = {}

    for class_name in CLASS_NAMES:
        class_dir = os.path.join(test_dir, class_name)
        if not os.path.exists(class_dir):
            continue

        for filename in os.listdir(class_dir):
            if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif")):
                image_path = os.path.join(class_dir, filename)
                test_images[image_path] = class_name

    return test_images


def predict_regression_scores(
    classifier, test_images: Dict[str, str]
) -> Tuple[List[float], List[int], List[str], List[Dict[str, float]]]:
    """Get regression scores for all test images.

    Args:
        classifier: Regression classifier instance
        test_images: Dict of image_path -> true_label

    Returns:
        Tuple of (scores, true_labels_numeric, image_paths, exif_data)
        - scores: Portrait probability scores (0.0 to 1.0)
        - true_labels_numeric: 1 for portrait, 0 for landscape
        - image_paths: Paths to images
        - exif_data: List of EXIF metadata dicts
    """
    scores = []
    true_labels = []
    image_paths = []
    exif_data = []

    for image_path, true_label in test_images.items():
        try:
            img_array = load_and_preprocess_image(image_path)

            # Get regression score
            if hasattr(classifier, "extract_exif_metadata"):
                predicted_class, confidence = classifier.predict(img_array, image_path)
                # Extract EXIF metadata
                exif_metadata = classifier.extract_exif_metadata(image_path)
            else:
                predicted_class, confidence = classifier.predict(img_array)
                exif_metadata = {"focal_length": -1, "f_number": -1, "shutter_speed": -1}

            # For regression models, confidence represents portrait score
            # If predicted as portrait, confidence is the score
            # If predicted as landscape, score is 1 - confidence
            if predicted_class == "portrait":
                score = confidence
            else:
                score = 1 - confidence

            scores.append(score)
            true_labels.append(1 if true_label == "portrait" else 0)
            image_paths.append(image_path)
            exif_data.append(exif_metadata)

        except Exception as e:
            print(f"Error processing {image_path}: {e}")

    return scores, true_labels, image_paths, exif_data


def plot_regression_scatter(
    scores: List[float], true_labels: List[int], classifier_name: str, output_path: str,
    exif_data: List[Dict[str, float]] = None
):
    """Create 3D scatter plot of regression predictions using EXIF parameters.

    Args:
        scores: Predicted portrait scores (0.0 to 1.0)
        true_labels: True labels (1=portrait, 0=landscape)
        classifier_name: Name of classifier
        output_path: Path to save plot
        exif_data: List of EXIF metadata dicts with focal_length, f_number, focal_length_35mm
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    scores = np.array(scores)
    true_labels = np.array(true_labels)

    # Calculate metrics
    mse = mean_squared_error(true_labels, scores)
    r2 = r2_score(true_labels, scores)
    predictions = (scores >= 0.5).astype(int)
    accuracy = (predictions == true_labels).mean()

    # Extract EXIF parameters for 3D plot
    if exif_data is not None:
        focal_lengths = np.array([d.get('focal_length', -1) for d in exif_data])
        f_numbers = np.array([d.get('f_number', -1) for d in exif_data])
        shutter_speeds = np.array([d.get('shutter_speed', -1) for d in exif_data])
        
        # Filter out invalid EXIF data
        valid_mask = (focal_lengths > 0) & (f_numbers > 0) & (shutter_speeds > 0)
        
        if valid_mask.sum() > 0:
            # Create 3D plot
            fig = plt.figure(figsize=(14, 10))
            ax = fig.add_subplot(111, projection='3d')
            
            # Separate by true class
            portrait_mask = (true_labels == 1) & valid_mask
            landscape_mask = (true_labels == 0) & valid_mask
            
            # Plot portrait images
            scatter_portrait = ax.scatter(
                focal_lengths[portrait_mask],
                f_numbers[portrait_mask],
                shutter_speeds[portrait_mask],
                c=scores[portrait_mask],
                cmap='Blues',
                s=100,
                alpha=0.7,
                marker='o',
                label='Portrait',
                edgecolors='black',
                linewidth=0.5
            )
            
            # Plot landscape images
            scatter_landscape = ax.scatter(
                focal_lengths[landscape_mask],
                f_numbers[landscape_mask],
                shutter_speeds[landscape_mask],
                c=scores[landscape_mask],
                cmap='Reds',
                s=100,
                alpha=0.7,
                marker='^',
                label='Landscape',
                edgecolors='black',
                linewidth=0.5
            )
            
            # Labels
            ax.set_xlabel('Focal Length (mm)', fontsize=11, fontweight='bold', labelpad=10)
            ax.set_ylabel('F-Number (Aperture)', fontsize=11, fontweight='bold', labelpad=10)
            ax.set_zlabel('Shutter Speed (sec)', fontsize=11, fontweight='bold', labelpad=10)
            
            ax.set_title(
                f"{classifier_name} - 3D EXIF Parameter Space\n"
                f"Accuracy: {accuracy:.2%} | MSE: {mse:.4f} | R²: {r2:.4f}\n"
                f"Valid EXIF: {valid_mask.sum()}/{len(scores)} images",
                fontsize=13,
                fontweight='bold',
                pad=20
            )
            
            # Add colorbar
            cbar = plt.colorbar(scatter_portrait, ax=ax, pad=0.1, shrink=0.8)
            cbar.set_label('Portrait Score', fontsize=10, fontweight='bold')
            
            ax.legend(loc='upper left', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"✓ 3D scatter plot saved to: {output_path}")
            plt.close()
            return
    
    # Fallback to 2D plot if no valid EXIF data
    print("⚠ No valid EXIF data found, creating 2D plot instead")
    
    # Separate by true class
    portrait_scores = scores[true_labels == 1]
    landscape_scores = scores[true_labels == 0]

    # Create figure
    plt.figure(figsize=(12, 8))

    # Scatter plot
    plt.scatter(
        np.arange(len(portrait_scores)),
        portrait_scores,
        c="blue",
        alpha=0.6,
        s=100,
        label="True: Portrait",
        marker="o",
    )
    plt.scatter(
        np.arange(len(landscape_scores)) + len(portrait_scores),
        landscape_scores,
        c="red",
        alpha=0.6,
        s=100,
        label="True: Landscape",
        marker="s",
    )

    # Decision threshold
    plt.axhline(
        y=0.5,
        color="green",
        linestyle="--",
        linewidth=2,
        label="Decision Threshold (0.5)",
        alpha=0.7,
    )

    # Ideal regions
    plt.axhspan(0.5, 1.0, alpha=0.1, color="blue", label="Portrait Region")
    plt.axhspan(0.0, 0.5, alpha=0.1, color="red", label="Landscape Region")

    # Labels and title
    plt.xlabel("Image Index", fontsize=12, fontweight="bold")
    plt.ylabel(
        "Portrait Score (0=Landscape, 1=Portrait)", fontsize=12, fontweight="bold"
    )
    plt.title(
        f"{classifier_name} - Regression Predictions\n"
        f"Accuracy: {accuracy:.2%} | MSE: {mse:.4f} | R²: {r2:.4f}",
        fontsize=14,
        fontweight="bold",
    )

    plt.ylim(-0.1, 1.1)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best", fontsize=10)

    # Add metrics text box
    textstr = f"Total Images: {len(scores)}\n"
    textstr += f"Portrait: {len(portrait_scores)}\n"
    textstr += f"Landscape: {len(landscape_scores)}\n"
    textstr += f"Mean Portrait Score: {portrait_scores.mean():.3f}\n"
    textstr += f"Mean Landscape Score: {landscape_scores.mean():.3f}"

    props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
    plt.text(
        0.02,
        0.98,
        textstr,
        transform=plt.gca().transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=props,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ Scatter plot saved to: {output_path}")
    plt.close()


def plot_regression_histogram(
    scores: List[float], true_labels: List[int], classifier_name: str, output_path: str
):
    """Create histogram of regression predictions by true class.

    Args:
        scores: Predicted portrait scores
        true_labels: True labels (1=portrait, 0=landscape)
        classifier_name: Name of classifier
        output_path: Path to save plot
    """
    scores = np.array(scores)
    true_labels = np.array(true_labels)

    portrait_scores = scores[true_labels == 1]
    landscape_scores = scores[true_labels == 0]

    # Create figure with subplots
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    # Portrait distribution
    axes[0].hist(portrait_scores, bins=20, color="blue", alpha=0.7, edgecolor="black")
    axes[0].axvline(
        x=0.5, color="green", linestyle="--", linewidth=2, label="Threshold"
    )
    axes[0].axvline(
        x=portrait_scores.mean(),
        color="darkblue",
        linestyle="-",
        linewidth=2,
        label=f"Mean: {portrait_scores.mean():.3f}",
    )
    axes[0].set_xlabel("Portrait Score", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Frequency", fontsize=11, fontweight="bold")
    axes[0].set_title(
        f"True Portrait Images (n={len(portrait_scores)})",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(0, 1)

    # Landscape distribution
    axes[1].hist(landscape_scores, bins=20, color="red", alpha=0.7, edgecolor="black")
    axes[1].axvline(
        x=0.5, color="green", linestyle="--", linewidth=2, label="Threshold"
    )
    axes[1].axvline(
        x=landscape_scores.mean(),
        color="darkred",
        linestyle="-",
        linewidth=2,
        label=f"Mean: {landscape_scores.mean():.3f}",
    )
    axes[1].set_xlabel("Portrait Score", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Frequency", fontsize=11, fontweight="bold")
    axes[1].set_title(
        f"True Landscape Images (n={len(landscape_scores)})",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(0, 1)

    # Overall title
    fig.suptitle(
        f"{classifier_name} - Score Distribution by True Class",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ Histogram saved to: {output_path}")
    plt.close()


def plot_regression_comparison(
    scores_dict: Dict[str, Tuple[List[float], List[int]]], output_path: str
):
    """Compare multiple regression models.

    Args:
        scores_dict: Dict of classifier_name -> (scores, true_labels)
        output_path: Path to save plot
    """
    fig, axes = plt.subplots(len(scores_dict), 1, figsize=(14, 5 * len(scores_dict)))

    if len(scores_dict) == 1:
        axes = [axes]

    for idx, (clf_name, (scores, true_labels)) in enumerate(scores_dict.items()):
        scores = np.array(scores)
        true_labels = np.array(true_labels)

        portrait_scores = scores[true_labels == 1]
        landscape_scores = scores[true_labels == 0]

        # Calculate metrics
        predictions = (scores >= 0.5).astype(int)
        accuracy = (predictions == true_labels).mean()
        mse = mean_squared_error(true_labels, scores)
        r2 = r2_score(true_labels, scores)

        # Scatter plot
        axes[idx].scatter(
            np.arange(len(portrait_scores)),
            portrait_scores,
            c="blue",
            alpha=0.6,
            s=80,
            label="Portrait",
            marker="o",
        )
        axes[idx].scatter(
            np.arange(len(landscape_scores)) + len(portrait_scores),
            landscape_scores,
            c="red",
            alpha=0.6,
            s=80,
            label="Landscape",
            marker="s",
        )
        axes[idx].axhline(y=0.5, color="green", linestyle="--", linewidth=2, alpha=0.7)
        axes[idx].axhspan(0.5, 1.0, alpha=0.05, color="blue")
        axes[idx].axhspan(0.0, 0.5, alpha=0.05, color="red")

        axes[idx].set_xlabel("Image Index", fontsize=11)
        axes[idx].set_ylabel("Portrait Score", fontsize=11)
        axes[idx].set_title(
            f"{clf_name} | Acc: {accuracy:.2%} | MSE: {mse:.4f} | R²: {r2:.4f}",
            fontsize=12,
            fontweight="bold",
        )
        axes[idx].set_ylim(-0.1, 1.1)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].legend(loc="best")

    fig.suptitle("Regression Model Comparison", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ Comparison plot saved to: {output_path}")
    plt.close()


def plot_regression_box(
    scores_dict: Dict[str, Tuple[List[float], List[int]]], output_path: str
):
    """Create box plot comparing regression models.

    Args:
        scores_dict: Dict of classifier_name -> (scores, true_labels)
        output_path: Path to save plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Prepare data for box plots
    portrait_data = []
    landscape_data = []
    labels = []

    for clf_name, (scores, true_labels) in scores_dict.items():
        scores = np.array(scores)
        true_labels = np.array(true_labels)

        portrait_data.append(scores[true_labels == 1])
        landscape_data.append(scores[true_labels == 0])
        labels.append(clf_name)

    # Portrait box plot
    bp1 = ax1.boxplot(
        portrait_data, labels=labels, patch_artist=True, showmeans=True, meanline=True
    )
    for patch in bp1["boxes"]:
        patch.set_facecolor("lightblue")
    ax1.axhline(y=0.5, color="green", linestyle="--", linewidth=2, alpha=0.5)
    ax1.axhline(y=1.0, color="blue", linestyle=":", linewidth=1, alpha=0.5)
    ax1.set_ylabel("Portrait Score", fontsize=12, fontweight="bold")
    ax1.set_title("True Portrait Images", fontsize=13, fontweight="bold")
    ax1.set_ylim(-0.1, 1.1)
    ax1.grid(True, alpha=0.3, axis="y")
    ax1.tick_params(axis="x", rotation=45)

    # Landscape box plot
    bp2 = ax2.boxplot(
        landscape_data, labels=labels, patch_artist=True, showmeans=True, meanline=True
    )
    for patch in bp2["boxes"]:
        patch.set_facecolor("lightcoral")
    ax2.axhline(y=0.5, color="green", linestyle="--", linewidth=2, alpha=0.5)
    ax2.axhline(y=0.0, color="red", linestyle=":", linewidth=1, alpha=0.5)
    ax2.set_ylabel("Portrait Score", fontsize=12, fontweight="bold")
    ax2.set_title("True Landscape Images", fontsize=13, fontweight="bold")
    ax2.set_ylim(-0.1, 1.1)
    ax2.grid(True, alpha=0.3, axis="y")
    ax2.tick_params(axis="x", rotation=45)

    fig.suptitle(
        "Regression Score Distribution Comparison", fontsize=16, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ Box plot saved to: {output_path}")
    plt.close()


def main():
    """Main function to generate regression plots."""
    print("=" * 80)
    print("REGRESSION MODEL VISUALIZATION")
    print("=" * 80)

    # Collect test images
    print("\nCollecting test images...")
    test_images = collect_test_images()

    if not test_images:
        print("ERROR: No test images found in data/raw/")
        print("Please add images to data/raw/portrait and data/raw/landscape")
        return

    print(f"Found {len(test_images)} test images")

    # Models to visualize
    models_to_plot = []

    # Check for regression_exif
    model_path_reg = os.path.join(MODEL_DIR, "regression_exif_classifier_latest.pkl")
    if os.path.exists(model_path_reg):
        print("\n📊 Loading regression_exif model...")
        config = {
            "input_shape": INPUT_SHAPE,
            "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES,
        }
        reg_exif = RegressionEXIFClassifier(config)
        reg_exif.load(model_path_reg)

        print("Predicting with regression_exif...")
        scores, labels, paths, exif_data = predict_regression_scores(reg_exif, test_images)
        models_to_plot.append(("Regression + EXIF", scores, labels))

        # Individual plots
        plot_regression_scatter(
            scores, labels, "Regression + EXIF", "regression_exif_scatter.png", exif_data
        )
        plot_regression_histogram(
            scores, labels, "Regression + EXIF", "regression_exif_histogram.png"
        )

    # Check for cnn_regression
    model_path_cnn = os.path.join(MODEL_DIR, "cnn_regression_classifier_latest.pkl")
    if os.path.exists(model_path_cnn):
        print("\n📊 Loading cnn_regression model...")
        config = {
            "input_shape": INPUT_SHAPE,
            "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES,
        }
        cnn_reg = CNNRegressionHybrid(config)
        cnn_reg.load(model_path_cnn)

        print("Predicting with cnn_regression...")
        scores, labels, paths, exif_data = predict_regression_scores(cnn_reg, test_images)
        models_to_plot.append(("CNN + Regression", scores, labels))

        # Individual plots
        plot_regression_scatter(
            scores, labels, "CNN + Regression", "cnn_regression_scatter.png", exif_data
        )
        plot_regression_histogram(
            scores, labels, "CNN + Regression", "cnn_regression_histogram.png"
        )

    # Comparison plots if multiple models
    if len(models_to_plot) >= 2:
        print("\n📊 Creating comparison plots...")
        scores_dict = {
            name: (scores, labels) for name, scores, labels in models_to_plot
        }
        plot_regression_comparison(scores_dict, "regression_comparison.png")
        plot_regression_box(scores_dict, "regression_boxplot.png")

    if not models_to_plot:
        print("\n⚠️  No regression models found!")
        print("Please train at least one regression model:")
        print("  poetry run python src/train.py regression_exif")
        print("  poetry run python src/train.py cnn_regression")
    else:
        print("\n" + "=" * 80)
        print("✓ All plots generated successfully!")
        print("=" * 80)


if __name__ == "__main__":
    main()
