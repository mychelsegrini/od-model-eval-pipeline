# Object Detection Model Evaluation Pipeline

![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)
![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)

**Author:** Mychel Segrini

**Affiliation:** Williams College and LASIGE, University of Lisbon

This pipeline was originally developed to measure the performance of the [EgoBlur](https://github.com/facebookresearch/EgoBlur) model by Meta when blurring faces and license plates in images taken in the streets of Lisbon. However, it is designed to be highly modular. You can easily modify the codebase to benchmark any object detection model and produce publication-ready visualizations (AP, AR, and ECE).

---

## Installation

For this installation, you will need to have `pip` and `python`. Go to your preferred directory and clone this repository. Use your preferred virtual environment. If you use Conda, paste the following for creating and activating a virtual environment:

```bash
conda create --name model-eval python=3.11 &&
conda activate model-eval
```

Then, for getting the required packages, paste the following:

```bash
pip install torch torchvision &&
pip install git+https://github.com/facebookresearch/detectron2.git@e0ec4e189d438848521aee7926f9900e114229f5 --no-build-isolation &&
pip install -r requirements.txt
```

If you will use EgoBlur, clone the repo and get the models from its [website](https://www.projectaria.com/tools/egoblur/):

```bash
git clone https://github.com/facebookresearch/EgoBlur
```

Create a `.env` file and configure the following environment variables. Modify them if you are using another model:

```python
ROOT_PATH = "/path/to/root/directory" 
LP_PATH = "models/ego_blur_lp_gen2.jit"
FACE_PATH = "models/ego_blur_face_gen2.jit"
DATA_PATH = "relative/path/to/images"
```

For `ROOT_PATH` and `DATA_PATH`, examples would be:

```python
ROOT_PATH = "/Users/username/lasige" 
DATA_PATH = "dataset"
```

Follow [these final installation instructions](https://github.com/wkentaro/labelme#installation) for installing and using LabelMe, an open-source image annotation tool. Use `uv` to install LabelMe, as it is the most recommended way.

Do any modification to the code to fit your model.

## Usage

The flow of the pipeline is basically the following:

![image](diagram.png)

For deeper information on each of the following steps, read the comments in the scripts. `utils.py` just has helper functions that assist the following scripts.

### 1. `create_jsons.py`

It takes a folder and runs the model on all of its images, generating individual JSONs that store the boxes predicted by the model that can later be interpreted by LabelMe, an open-source image annotation tool. 

Run it as:

```bash
python create_jsons.py
```

If you have a big batch of images, it is preferrable to have a GPU. The code will recognize easily if you have an NVIDIA GPU.

### 2. `LabelMe`

Using LabelMe, you can verify each image in the batch, deleting false positives and correcting false negatives. Then, you can build the ground truth that allow benchmarking. 

The JSONs have the same name as their respective images, so opening the directory in LabelMe will automatically allow you to see each image with its predicted bounding boxes. Open LabelMe with the following code:

```bash
uv tool run labelme
```

Click in "Open Directory" and open the batch of images. The software is pretty intuitive, but here are a few shortcuts:

- `D` moves to the next image
- `A` moves to the previous image
- `delete` deletes the selected boxes
- `Cmd + A` or `Ctrl + A` selects all boxes in an image
- `Cmd + R` or `Ctrl + R` enables the creation of a rectangular box
- `Cmd + J`or `Ctrl + J` enables the "Edit Shapes" mode

Use the Annotation List on the right side to select boxes easily without moving the pointer significantly.

### 3. `compile_gt.py`
It pre-compiles a directory of LabelMe JSON annotations into a high-speed PyTorch binary dictionary. This allows for zero-latency data loading during model evaluation and training by bypassing the need to parse thousands of text files iteratively.

Run it as:

```bash
python compile_gt.py
```

### 4. `measure.py`
It runs inference across a validation set, scales bounding boxes, and calculates the maximum Intersection over Union (IoU) against a pre-compiled ground truth tensor dictionary. It also resolves duplicate detections dynamically using vectorized Pandas operations to output a clean CSV ready for Expected Calibration Error (ECE), Average Precision (AP), and Average Recall (AR) calculations.

Run it as:

```bash
python measure.py
```

### 5. `plot.py`
It reads the standardized prediction metrics from the inference pipeline, calculates  the Expected Calibration Error (ECE), Average Precision (AP), and Average Recall (AR), and saves publication-ready visualizations on the disk.

Run it as:

```bash
python plot.py
```

Then, you will get a `png` file like this:

![image](example.png)

## License
    Copyright [2026] [Mychel Lopes Segrini]

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.