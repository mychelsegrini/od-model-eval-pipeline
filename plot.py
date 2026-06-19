'''
Evaluation Visualization Suite.

Reads the standardized prediction metrics from the inference pipeline, calculates 
the Expected Calibration Error (ECE), Average Precision (AP), and Average Recall (AR),
and generates publication-ready visualizations.
'''

#Needed imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.calibration import calibration_curve
from dotenv import load_dotenv
import os

def calculate_ece(y_true: np.ndarray, y_scores: np.ndarray, n_bins: int = 10) -> float:
    """
    Calculates the Expected Calibration Error (ECE) for model predictions.

    Args:
        y_true (np.ndarray): ground truth binary labels indicating true positive matches
        y_scores (np.ndarray): confidence scores predicted by the model
        n_bins (int): number of equally spaced bins to divide the confidence scores into

    Returns:
        float: The calculated Expected Calibration Error score.
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = len(y_true)
    
    for i in range(n_bins):
        bin_lower = bin_edges[i]
        bin_upper = bin_edges[i + 1]
        
        # Ensure the final bin includes the absolute 1.0 boundary
        if i == n_bins - 1:
            in_bin = (y_scores >= bin_lower) & (y_scores <= bin_upper)
        else:
            in_bin = (y_scores >= bin_lower) & (y_scores < bin_upper)
        
        if not np.any(in_bin):
            continue
            
        # Mathematical components of ECE
        bin_accuracy = np.mean(y_true[in_bin])
        bin_confidence = np.mean(y_scores[in_bin])
        bin_weight = np.sum(in_bin) / total_samples
        
        ece += bin_weight * np.abs(bin_accuracy - bin_confidence)
        
    return ece

def plot_evaluation_metrics(
    y_true: np.ndarray, 
    y_scores: np.ndarray, 
    iou_thresh: float, 
    save_path: str = "evaluation_metrics.png"
):
    """
    Plots a Precision-Recall Curve and a Calibration Reliability Diagram and saves it to disk.

    Args:
        y_true (np.ndarray): ground truth binary labels indicating true positive matches
        y_scores (np.ndarray): confidence scores predicted by the model
        iou_thresh (float): the intersection over union threshold used to evaluate these predictions
        save_path (str): filepath where the final high-resolution plot will be saved
    """
    # Create a wide figure with two subplots side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # ==========================================
    # CHART 1: Precision-Recall Curve
    # ==========================================
    # Calculate the curve points and the Average Precision (AP)
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    ap_score = average_precision_score(y_true, y_scores)
    
    # Calculate the Average Recall (AR) across all confidence thresholds
    ar_score = np.mean(recall)

    # Inject both AP and AR into the legend label
    metrics_label = f'AP = {ap_score:.3f} | AR = {ar_score:.3f}'

    ax1.plot(recall, precision, color='blue', linewidth=2, label=metrics_label)
    ax1.set_title(f'Precision-Recall Curve for EgoBlur (IoU $\geq$ {iou_thresh})', fontsize=14)
    ax1.set_xlabel('Recall (Sensitivity)', fontsize=12)
    ax1.set_ylabel('Precision (Positive Predictive Value)', fontsize=12)
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05]) # Slight padding on top
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend(loc='lower left', fontsize=12)

    # ==========================================
    # CHART 2: Calibration Reliability Diagram
    # ==========================================
    # 1. Calculate the actual ECE score mathematically
    ece_score = calculate_ece(y_true, y_scores, n_bins=10)

    # 2. Split the confidence scores into 10 equally sized bins for plotting
    prob_true, prob_pred = calibration_curve(y_true, y_scores, n_bins=10, strategy='uniform')

    # Plot the perfect calibration line (y = x)
    ax2.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly Calibrated')
    
    # 3. Plot the model's actual calibration and inject ECE into the legend
    ax2.plot(prob_pred, prob_true, marker='o', color='red', linewidth=2, label=f'Model Calibration (ECE = {ece_score:.3f})')
    
    ax2.set_title('Reliability Diagram for EgoBlur (Calibration)', fontsize=14)
    ax2.set_xlabel('Mean Predicted Confidence', fontsize=12)
    ax2.set_ylabel('Actual Fraction of True Positives', fontsize=12)
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend(loc='upper left', fontsize=12)

    # ==========================================
    # EXPORTING (Server-Safe)
    # ==========================================
    plt.tight_layout()
    
    # Save the plot with a high DPI for clean, publication-ready resolution
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    # Close the figure to free up RAM (Crucial when running on a headless server)
    plt.close(fig) 
    
    print(f"Plot successfully saved to: {save_path}")

# ==========================================
# EXECUTION HUB
# ==========================================
# Fetch paths from environment variables and run plot_evaluation_metrics().

if __name__ == "__main__":
    load_dotenv()
    ROOT_PATH = os.getenv("ROOT_PATH")

    if ROOT_PATH is None:
        raise ValueError("ROOT_PATH environment variable is not set. Please check your .env file.")
    
    DATA_RELATIVE_PATH = os.getenv("DATA_PATH")

    if DATA_RELATIVE_PATH is None:
        raise ValueError("DATA_PATH environment variable is not set. Please check your .env file.")
    
    CSV_FILE = os.path.join(ROOT_PATH, DATA_RELATIVE_PATH, "data.csv")
    OUTPUT_IMAGE = os.path.join(ROOT_PATH, DATA_RELATIVE_PATH, "evaluation_metrics.png")
    IOU_THRESHOLD = 0.5  # Ensure this matches what you used in measure.py

    print(f"Reading evaluation metrics from {CSV_FILE}...")
    df = pd.read_csv(CSV_FILE)

    # Extract NumPy arrays from the Pandas DataFrame
    y_true = df['is_true_positive'].values
    y_scores = df['scores'].values

    plot_evaluation_metrics(y_true, y_scores, IOU_THRESHOLD, save_path=OUTPUT_IMAGE)