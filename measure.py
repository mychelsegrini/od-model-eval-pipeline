'''
Runs inference across a validation set, scales bounding boxes, and calculates the maximum 
Intersection over Union (IoU) against a pre-compiled ground truth tensor dictionary. 
Resolves duplicate detections dynamically using vectorized Pandas operations to output a 
clean CSV ready for Expected Calibration Error (ECE), Average Precision (AP), and Average Recall (AR) calculations.
'''

#Needed imports for any model.
import pandas as pd
import torch
import cv2
import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from torchvision.ops import box_iou
from scripts.utils import get_image_tensor, read_image, scale, build_detector

# EgoBlur specific import for model handling and image processing. Change the imports if you want to change the model.
from gen2.script.predictor import ClassID

# Detectron2 imports needed to patch TorchScript models 
from detectron2.structures import Boxes
from detectron2.export.torchscript_patch import patch_instances

# Optional tqdm for performance monitoring
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable
    
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

# Temporary mapping to bypass dynamic Python objects in TorchScript models
PATCH_INSTANCES_FIELDS = {
    "proposal_boxes": Boxes,
    "objectness_logits": torch.Tensor,
    "pred_boxes": Boxes,
    "scores": torch.Tensor,
    "pred_classes": torch.Tensor,
    "pred_masks": torch.Tensor,
}    

def run_model(path: str, face_model_path: str, lp_model_path: str, face_score_threshold: float = 0.01,
    lp_score_threshold: float = 0.01, nms_iou_threshold: float = 0.5, scale_factor_detections: float = 1.75
) -> Dict[str, List[Any]]:
    """
    Executes deep learning inference across an entire directory of images, extracts bounding 
    boxes, and safely scales them within the exact pixel boundaries of their respective frames.

    Args:
        path (str): directory containing the target validation images
        face_model_path (str): filepath to the compiled TorchScript face detection model
        lp_model_path (str): filepath to the compiled TorchScript license plate detection model
        face_score_threshold (float): minimum confidence to record a face prediction
        lp_score_threshold (float): minimum confidence to record a license plate prediction
        nms_iou_threshold (float): IoU threshold for internal Non-Maximum Suppression
        scale_factor_detections (float): multiplier to expand bounding boxes for privacy safety

    Returns:
        Dict[str, List[Any]]: a columnar data structure (Dictionary of Lists) containing 
                              aligned arrays for images, boxes, scores, and classes.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    face_detector = build_detector( face_model_path, ClassID.FACE, face_score_threshold, nms_iou_threshold, device)
    lp_detector = build_detector(lp_model_path, ClassID.LICENSE_PLATE, lp_score_threshold, nms_iou_threshold, device)

    filenames = sorted(f for f in os.listdir(path) if f.lower().endswith(IMAGE_EXTENSIONS))
    
    if not filenames:
        print(f"No images found in {path}")
        return {}

    print(f"Found {len(filenames)} image(s). Starting Inference...\n")

    processed = 0
    failed = 0

    # Initialize the standardized columnar format for seamless Pandas integration later
    data = {
        "images": [],
        "boxes": [],
        "scores": [],
        "classes": []
    }
    
    with patch_instances(PATCH_INSTANCES_FIELDS):
        for filename in tqdm(filenames, desc="Blurring", unit="img"):
            img_path = os.path.join(path, filename)

            try:
                bgr_image = read_image(img_path)
                # Safely extract dimensions for dynamic boundary clamping
                img_h, img_w = bgr_image.shape[:2]
            except Exception as exc:
                print(f"  skip {filename}: could not read ({exc})")
                failed += 1
                continue

            # Convert BGR array to hardware-mapped PyTorch Tensor [C, H, W]
            image_tensor = get_image_tensor(bgr_image, device)

            # Add batch dimension -> [1, C, H, W]
            batched = image_tensor.unsqueeze(0)
            img_batch, orig_img_hw_list, model_input_hw_list = face_detector.pre_process(batched)

            # ==========================================
            # FACE INFERENCE
            # ==========================================
            face_preds = face_detector.inference(img_batch)
            face_detections = face_detector.get_detections(
                output_tensor=face_preds, timestamp_s=0.0, stream_id="",
                rotation_angle=0.0, model_input_hw_list=model_input_hw_list,
                target_img_hw_list=orig_img_hw_list,
            )[0]

            # ==========================================
            # LICENSE PLATE INFERENCE
            # ==========================================
            lp_preds = lp_detector.inference(img_batch)
            lp_detections = lp_detector.get_detections(
                output_tensor=lp_preds, timestamp_s=0.0, stream_id="",
                rotation_angle=0.0, model_input_hw_list=model_input_hw_list,
                target_img_hw_list=orig_img_hw_list,
            )[0]

            original_size = len(data["boxes"])
            frame_boxes = []
            
            # Extract face tensors into native Python lists if detections exist
            if face_detections is not None and face_detections.face_bboxes.size > 0:
                frame_boxes.extend(face_detections.face_bboxes.tolist())
                data["classes"].extend(["face"] * len(face_detections.face_bboxes))
                data["scores"].extend(face_detections.face_scores.tolist())

            # Extract license plate tensors into native Python lists if detections exist
            if lp_detections is not None and lp_detections.lp_bboxes.size > 0:
                frame_boxes.extend(lp_detections.lp_bboxes.tolist())
                data["classes"].extend(["plate"]*len(lp_detections.lp_bboxes))
                data["scores"].extend(lp_detections.lp_scores.tolist())

            # Scale boxes dynamically, constrained strictly by this specific image's resolution
            frame_boxes = scale(frame_boxes, scale_factor_detections, max_width=img_w, max_height=img_h)
            
            data["boxes"].extend(frame_boxes)
            data["images"].extend([filename] * (len(data["boxes"]) - original_size))
            
            processed += 1

    print(f"\nDone. {processed} processed, {failed} skipped.")
    return data

def calculate_iou(data: Dict[str, List[Any]], path: str) -> Dict[str, List[Any]]:
    """
    Computes a bipartite matching between model predictions and the pre-compiled ground truth tensors.
    Utilizes PyTorch's optimized `box_iou` to perform matrix multiplications rather than nested loops.

    Args:
        data (Dict[str, List[Any]]): the columnar dictionary generated by `run_model`
        path (str): the directory containing the `compiled_gt.pt` ground truth binary

    Returns:
        Dict[str, List[Any]]: the mutated data dictionary, now appended with `max_iou`, 
                              `gt_box_ids`, and `is_true_positive` arrays
    """
    GT_DATA = torch.load(os.path.join(path, "compiled_gt.pt"))
    i = 0
    j = 0

    ious = []
    gt_box_ids = []
    num_predictions = len(data["boxes"])
    
    # Iterate through predictions, grouping them by image using a two-pointer sliding window
    while i < num_predictions and j < num_predictions:
        img_name = data["images"][i]

        j += 1
        # Advance the 'j' pointer until we hit a new image name
        if j < num_predictions and data["images"][j] == img_name: 
            continue

        img_gt = GT_DATA.get(img_name)

        # Handle images with zero ground truth targets (all predictions are inherently false positives)
        if img_gt is None or len(img_gt["gt_boxes"]) == 0:
            ious.extend([0.0] * (j - i))
            gt_box_ids.extend([None] * (j - i))
        else:
            gt_tensor = img_gt["gt_boxes"]
            pred_tensor = torch.tensor(data["boxes"][i:j], dtype=torch.float32)

            # Generate an IoU matrix of shape [N_preds, M_ground_truths]
            iou_matrix = box_iou(pred_tensor, gt_tensor)
            
            # Collapse the matrix along dimension 1 to find the single best ground truth match per prediction
            iou_max, indexes = iou_matrix.max(dim=1)

            ious.extend(iou_max.tolist())
            gt_box_ids.extend(indexes.tolist())
        
        i = j # Move the start pointer forward to the next image block
        
    data["max_iou"] = ious
    data["gt_box_ids"] = gt_box_ids

    # Base logical thresholding (Duplicate clashes handled downstream in Pandas)
    IOU_THRESHOLD = 0.5
    data["is_true_positive"] = [1 if iou >= IOU_THRESHOLD else 0 for iou in data["max_iou"]]

    return data

# ==========================================
# EXECUTION HUB
# ==========================================
#Fetch paths from environment variables and run run_model() and calculate_iou(). Generate the final CSV file.
if __name__ == "__main__":
    load_dotenv()

    ROOT_PATH = os.getenv("ROOT_PATH")
    if ROOT_PATH is None:
        raise ValueError("ROOT_PATH environment variable is not set. Please check your .env file.")

    FACE_RELATIVE_PATH = os.getenv("FACE_PATH")
    LP_RELATIVE_PATH = os.getenv("LP_PATH")
    DATA_RELATIVE_PATH = os.getenv("DATA_PATH")

    if FACE_RELATIVE_PATH is None or LP_RELATIVE_PATH is None or DATA_RELATIVE_PATH is None:
        raise ValueError("At least one relative path environment variable is not set. Please check your .env file.")

    FACE_MODEL_PATH = os.path.join(ROOT_PATH, FACE_RELATIVE_PATH)
    LP_MODEL_PATH = os.path.join(ROOT_PATH, LP_RELATIVE_PATH)
    PATH = os.path.join(ROOT_PATH, DATA_RELATIVE_PATH)

    # 1. Execute Inference Engine
    data = run_model(PATH, 
        face_model_path=FACE_MODEL_PATH,
        lp_model_path=LP_MODEL_PATH)

    # 2. Compute Mathematical Evaluation Metrics
    if data:
        data = calculate_iou(data, PATH)

        print("\n--- Array Length Sanity Check ---")
        for key, value in data.items():
            print(f"{key}: {len(value)} items")
        print("---------------------------------\n")

        # 3. Vectorized Data Normalization
        df = pd.DataFrame(data)

        CSV_PATH = os.path.join(PATH, "data.csv")

        # Sort dynamically: highest confidence predictions claim True Positive status first
        df = df.sort_values(by=['images', 'scores'], ascending=[True, False])

        # Flag subsequent predictions hitting the same ground truth box as false positives
        is_duplicate = df.duplicated(subset=['images', 'gt_box_ids'], keep='first')
        has_gt = df['gt_box_ids'].notna()
        df.loc[is_duplicate & has_gt, 'is_true_positive'] = 0

        df.to_csv(CSV_PATH, index=False)