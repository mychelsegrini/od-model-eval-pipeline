"""
Defines helper functions that will be useful in the other parts of the pipeline for model evaluation.
"""

#Needed imports for any model.
import torch
import numpy as np
import cv2
from typing import List

# EgoBlur specific import for model handling and image processing. Change the imports if you want to change the model.
from gen2.script.predictor import EgoblurDetector

# Fixed input sizes required by EgoBlur's architecture
RESIZE_MIN = 1200
RESIZE_MAX = 1200

def get_image_tensor(bgr_image: np.ndarray, device: str) -> torch.Tensor:
    """
    Transforms a BGR image array into a PyTorch tensor with shuffled dimensions.
    Converts from OpenCV's native HWC (Height, Width, Channels) format to 
    PyTorch's required CHW (Channels, Height, Width) format.

    Args:
        bgr_image (np.ndarray): Image array in BGR format.
        device (str): Hardware the tensor will be allocated to (e.g., 'cpu' or 'cuda').

    Returns:
        torch.Tensor: The formatted image tensor ready for neural network ingestion.
    """
    bgr_image_transposed = np.transpose(bgr_image, (2, 0, 1))
    image_tensor = torch.from_numpy(bgr_image_transposed).to(device)

    return image_tensor


def read_image(image_path: str) -> np.ndarray:
    """
    Reads an image from disk into a NumPy array in BGR color format.
    Automatically converts 2D grayscale images into 3-channel BGR representations.

    Args:
        image_path (str): Absolute or relative path to the image file.

    Returns:
        np.ndarray: The loaded image with dimensions ordered as Height, Width, Channels (HWC).
    """
    bgr_image = cv2.imread(image_path)
    
    # Expand grayscale to 3 channels to prevent tensor dimension crashes downstream
    if len(bgr_image.shape) == 2:
        bgr_image = cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2BGR)
        
    return bgr_image


def scale_box(
    box: List[float], scale: float, max_width: int, max_height: int
) -> List[float]:
    """  
    Scales a single bounding box by a multiplier from its center point, 
    clamping the final coordinates to ensure they do not exceed image boundaries.

    Args:
        box (List[float]): A single detection box in the format [xmin, ymin, xmax, ymax].
        scale (float): The multiplier to expand or shrink the box.
        max_width (int): The absolute width of the underlying image in pixels.
        max_height (int): The absolute height of the underlying image in pixels.

    Returns:
        List[float]: A scaled bounding box safely constrained as [x'min, y'min, x'max, y'max].
    """
    x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
    w = x2 - x1
    h = y2 - y1

    xc = x1 + w / 2
    yc = y1 + h / 2

    w = scale * w
    h = scale * h

    x1 = max(xc - w / 2, 0)
    y1 = max(yc - h / 2, 0)

    x2 = min(xc + w / 2, max_width)
    y2 = min(yc + h / 2, max_height)

    return [x1, y1, x2, y2]


def scale(
    detections: List[List[float]], 
    scale_factor_detections: float, 
    max_width: int, 
    max_height: int
) -> List[List[float]]:
    """
    Applies a uniform scaling factor to an entire batch of bounding boxes.

    Args:
        detections (List[List[float]]): A list of boxes, each formatted as [xmin, ymin, xmax, ymax].
        scale_factor_detections (float): The multiplier to apply to each box.
        max_width (int): The absolute width of the image to clamp bounds against.
        max_height (int): The absolute height of the image to clamp bounds against.

    Returns:
        List[List[float]]: The modified list of scaled bounding boxes.
    """
    if scale_factor_detections != 1.0:
        for i, value in enumerate(detections):
            detections[i] = scale_box(value, scale_factor_detections, max_width, max_height)
            
    return detections


def build_detector(
    model_path: str, 
    detection_class: str, 
    score_threshold: float, 
    nms_iou_threshold: float, 
    device: str
) -> EgoblurDetector:
    """
    Initializes and configures an EgoBlur model object with strict input sizing.
    
    Args:
        model_path (str): Filepath to the compiled TorchScript (.jit) model.
        detection_class (str): The target label string (e.g., 'face' or 'license_plate').
        score_threshold (float): Minimum confidence required to register a positive detection.
        nms_iou_threshold (float): Intersection-over-Union limit for discarding duplicate boxes.
        device (str): Hardware execution target ('cpu' or 'cuda').

    Returns:
        EgoblurDetector: An instantiated inference engine ready to process batches.
    """
    return EgoblurDetector(
        model_path=model_path,
        device=device,
        detection_class=detection_class,
        score_threshold=score_threshold,
        nms_iou_threshold=nms_iou_threshold,
        resize_aug={
            "min_size_test": RESIZE_MIN,
            "max_size_test": RESIZE_MAX,
        },
    )