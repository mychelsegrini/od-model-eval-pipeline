"""
Takes a folder and runs the model on all of its images, generating individual JSONs that store the predicted boxes
that can later be interpreted by LabelMe, an open-source image annotation tool. This implementation is specific for EgoBlur,
a face-and-license-plate blurring model by Meta, but can be easily modified for other models.
"""

#Needed imports for any model.
import json
import os
from dotenv import load_dotenv
import cv2
import torch
import numpy as np
from typing import List
from scripts.utils import get_image_tensor, read_image, scale, build_detector

# Optional tqdm for performance monitoring
try:
    from tqdm.auto import tqdm
except ImportError:  
    def tqdm(iterable, **_kwargs):
        return iterable

# EgoBlur specific import for model handling and image processing. Change the imports if you want to change the model.
from gen2.script.predictor import ClassID

# Detectron2 imports needed to patch TorchScript models 
from detectron2.structures import Boxes
from detectron2.export.torchscript_patch import patch_instances

#List of allowed extensions for the images.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

# This dictionary is required to temporarily patch Detectron2's internal classes.
# TorchScript (.jit) models struggle with dynamic custom Python objects, so this maps them to raw Tensors.
PATCH_INSTANCES_FIELDS = {
    "proposal_boxes": Boxes,
    "objectness_logits": torch.Tensor,
    "pred_boxes": Boxes,
    "scores": torch.Tensor,
    "pred_classes": torch.Tensor,
    "pred_masks": torch.Tensor,
}

def export_to_labelme(image_path: str, pred_boxes: List[List[float]], pred_classes: List[str], output_dir: str):
    """
    Converts a single frame's raw predictions into a saved JSON file.

    Args:
        image_path (str): path to the original raw image.
        pred_boxes (list): a list of bounding boxes, each [xmin, ymin, xmax, ymax]
        pred_classes (list): a list of strings matching the box (for EgoBlur, "face" or "plate")
        output_dir (str): where to save the resulting JSON file.

    Saves the JSON file to the output directory.
    """

    # 1. Read image to get exact pixel dimensions for LabelMe's canvas to render properly
    img = cv2.imread(image_path)
    height, width, _ = img.shape
    image_name = os.path.basename(image_path)

    # 2. Build the basic LabelMe file skeleton required by the LabelMe app
    labelme_data = {
        "version": "6.3.1", #LabelMe current version (change if necessary)
        "flags": {},
        "shapes": [],
        "imagePath": image_name,
        "imageData": None,  # Keeping this None keeps files lightweight (prevents base64 encoding the image inside the JSON)
        "imageHeight": height,
        "imageWidth": width,
    }

    # 3. Populate the 'shapes' array with our model's predicted bounding boxes
    for box, cls_name in zip(pred_boxes, pred_classes):
        xmin, ymin, xmax, ymax = box

        shape_entry = {
            "label": cls_name,
            "points": [
                [float(xmin), float(ymin)],  # Top-left corner
                [float(xmax), float(ymax)],  # Bottom-right corner
            ],
            "group_id": None,
            "description": "",
            "shape_type": "rectangle",
            "flags": {},
        }
        labelme_data["shapes"].append(shape_entry)

    # 4. Save the JSON file with the exact same filename base as the image so LabelMe pairs them automatically
    base_name = os.path.splitext(image_name)[0]
    json_filename = os.path.join(output_dir, f"{base_name}.json")

    with open(json_filename, "w") as f:
        json.dump(labelme_data, f, indent=2)

def process_folder(path: str, face_model_path: str, lp_model_path: str, face_score_threshold: float = 0.3,
    lp_score_threshold: float = 0.3, nms_iou_threshold: float = 0.5, scale_factor_detections: float = 1.75):
    """
    Runs all functions needed to process an entire folder of images and save JSON files in the same folder.
    Modify arguments, detector initialization, pre-processing, and inference if using different models.

    Args:
        path (str): directory containing the target validation images
        face_model_path (str): where the model for face detection is
        lp_model_path (str): where the model for license-plate detection is
        face_score_threshold (float): confidence score threshold for the face detection model
        lp_score_threshold (float): confidence score threshold for the face detection model
        nms_iou_threshold (float): threshold for discarding overlapping boxes during Non-Maximum Suppression
        scale_factor_detections (float): scaling factor
    """

    # Automatically detect if a GPU is available or fall back to CPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Executing models on: {device.upper()}")

    # Initialize the two independent models
    face_detector = build_detector(
        face_model_path, 
        ClassID.FACE, 
        face_score_threshold, 
        nms_iou_threshold,
        device
    )

    lp_detector = build_detector(
        lp_model_path,
        ClassID.LICENSE_PLATE,
        lp_score_threshold,
        nms_iou_threshold,
        device
    )

    # Gather all valid images in the target directory
    filenames = sorted(
        f for f in os.listdir(path) if f.lower().endswith(IMAGE_EXTENSIONS)
    )
    if not filenames:
        print(f"No images found in {path}")
        return

    print(f"Found {len(filenames)} image(s). Starting...\n")

    processed = 0
    failed = 0

    # Apply the Detectron2 compatibility patch for the duration of the inference loop
    with patch_instances(PATCH_INSTANCES_FIELDS):
        for filename in tqdm(filenames, desc="Labeling", unit="img"):
            img_path = os.path.join(path, filename)

            # 1. Load the raw image
            try:
                bgr_image = read_image(img_path)
                img_h, img_w = bgr_image.shape[:2]
            except Exception as exc:
                print(f"  skip {filename}: could not read ({exc})")
                failed += 1
                continue

            # 2. Convert standard OpenCV BGR image into a PyTorch Tensor
            image_tensor = get_image_tensor(bgr_image, device)

            # PyTorch models expect batches of images: Shape [Batch, Channels, Height, Width]
            # unsqueeze(0) adds a fake batch dimension of 1 -> [1, C, H, W]
            batched = image_tensor.unsqueeze(0)
            
            # Move the image tensor to the exact same hardware (CPU/GPU) as the model
            batched = batched.to(device)

            # 3. Pre-process: Resizes and pads the image to the 1200px requirement for EgoBlur
            img_batch, orig_img_hw_list, model_input_hw_list = face_detector.pre_process(batched)

            # ==========================================
            # FACE DETECTION
            # ==========================================
            # The actual neural network forward pass
            face_preds = face_detector.inference(img_batch)
            
            # Post-process: Convert raw model logits back into original image pixel coordinates
            face_detections = face_detector.get_detections(output_tensor=face_preds,
                timestamp_s=0.0,
                stream_id="",
                rotation_angle=0.0,
                model_input_hw_list=model_input_hw_list,
                target_img_hw_list=orig_img_hw_list,
            )[0] # Extract the first (and only) image from the batch

            # ==========================================
            # LICENSE PLATE DETECTION
            # ==========================================
            lp_preds = lp_detector.inference(img_batch)
            lp_detections = lp_detector.get_detections(output_tensor=lp_preds,
                timestamp_s=0.0,
                stream_id="",
                rotation_angle=0.0,
                model_input_hw_list=model_input_hw_list,
                target_img_hw_list=orig_img_hw_list,
            )[0]

            boxes = []
            classes = []

            # 4. Extract boxes from the EgoBlur wrapper classes and convert to standard Python lists
            # .size > 0 checks the underlying numpy array to ensure we actually found faces
            if face_detections is not None and face_detections.face_bboxes.size > 0:
                boxes.extend(face_detections.face_bboxes.tolist())
                classes.extend(["face"] * len(face_detections.face_bboxes))

            if lp_detections is not None and lp_detections.lp_bboxes.size > 0:
                boxes.extend(lp_detections.lp_bboxes.tolist())
                classes.extend(["plate"]*len(lp_detections.lp_bboxes))

            # 5. Expand the boxes slightly to ensure total privacy coverage
            boxes = scale(boxes, scale_factor_detections, max_width=img_w, max_height=img_h)
            
            # 6. Save the results as a LabelMe compatible JSON
            export_to_labelme(img_path, boxes, classes, path)

            processed += 1

    print(f"\nDone. {processed} processed, {failed} skipped. Output: {path}")

# ==========================================
# SCRIPT EXECUTION
# ==========================================
# Fetch paths from environment variables and run process_folder()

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

# Kick off the folder processing.
process_folder(PATH, 
        face_model_path=FACE_MODEL_PATH,
        lp_model_path=LP_MODEL_PATH)