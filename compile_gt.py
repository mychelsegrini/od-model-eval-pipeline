'''
Pre-compiles a directory of LabelMe JSON annotations into a high-speed PyTorch binary dictionary.
This allows for zero-latency data loading during model evaluation and training by bypassing
the need to parse thousands of text files iteratively.
'''

# Needed imports
import os
import glob
import json
import torch
from dotenv import load_dotenv
from typing import Dict, Any

# Optional tqdm for performance monitoring
try:
    from tqdm.auto import tqdm
except ImportError:  
    def tqdm(iterable, **_kwargs):
        return iterable

def compile_dataset_to_tensors(target_dir: str, output_filename: str = "compiled_ground_truth.pt"):
    """
    Reads all individual LabelMe JSONs, safely normalizes coordinates, converts them 
    to PyTorch tensors, and serializes them into a single binary file.

    Args:
        target_dir (str): The absolute path to the folder containing the .json files.
        output_filename (str): The name of the resulting binary file (defaults to compiled_ground_truth.pt).
    """
    # This will hold our final mapping: {"frame_01.jpg": {"gt_boxes": Tensor([N, 4]), "gt_classes": [...]}}
    compiled_ground_truth: Dict[str, Dict[str, Any]] = {}
    
    # Find all JSON files in the target directory
    json_files = glob.glob(os.path.join(target_dir, "*.json"))
    
    if not json_files:
        print(f"No JSON files found in {target_dir}. Exiting.")
        return

    print(f"Found {len(json_files)} LabelMe files. Compiling to tensors...")
    
    for json_path in tqdm(json_files, desc="Compiling", unit="file"):
        with open(json_path, "r") as f:
            data = json.load(f)
            
        image_name = data["imagePath"]
        shapes = data.get("shapes", [])
        
        boxes = []
        classes = []
        
        for shape in shapes:
            points = shape["points"]
            
            # Extract raw coordinates
            x_coords = [float(points[0][0]), float(points[1][0])]
            y_coords = [float(points[0][1]), float(points[1][1])]
            
            # Safely flatten into [xmin, ymin, xmax, ymax] regardless of drawing direction
            flat_box = [
                min(x_coords), 
                min(y_coords),
                max(x_coords), 
                max(y_coords)
            ]
            boxes.append(flat_box)
            classes.append(shape["label"])
            
        # =========================================================
        # TENSOR CONVERSION
        # =========================================================
        # If the image has objects, create an [N, 4] tensor matrix
        if len(boxes) > 0:
            box_tensor = torch.tensor(boxes, dtype=torch.float32)
        else:
            # If the image is empty (no faces/plates), create an empty [0, 4] tensor
            # This maintains dimensional consistency and prevents math crashes downstream.
            box_tensor = torch.empty((0, 4), dtype=torch.float32)
            
        # Store both the pre-compiled tensor and the list of class strings
        compiled_ground_truth[image_name] = {
            "gt_boxes": box_tensor,
            "gt_classes": classes
        }
        
    # =========================================================
    # SERIALIZATION
    # =========================================================
    # Construct the safe output file path
    output_path = os.path.join(target_dir, output_filename)
    
    # Freeze the entire dictionary to disk as a compiled C++ binary
    torch.save(compiled_ground_truth, output_path)
    print(f"\nSuccess! Saved pre-compiled tensors to: {output_path}")


# ==========================================
# SCRIPT EXECUTION
# ==========================================
# Fetch paths from environment variables and run compile_dataset_to_tensors()
if __name__ == "__main__":
    load_dotenv()

    ROOT_PATH = os.getenv("ROOT_PATH")
    if ROOT_PATH is None:
        raise ValueError("ROOT_PATH environment variable is not set. Please check your .env file.")

    DATA_RELATIVE_PATH = os.getenv("DATA_PATH")
    if DATA_RELATIVE_PATH is None:
        raise ValueError("DATA_PATH environment variable is not set. Please check your .env file.")

    PATH = os.path.join(ROOT_PATH, DATA_RELATIVE_PATH)
    
    compile_dataset_to_tensors(PATH)