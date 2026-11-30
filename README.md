# 🤖 AICI Indoor Perception Challenge

**Autonomous Indoor Object Detection and Mapping System**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![ROS2 Humble](https://img.shields.io/badge/ROS2-Humble-brightgreen.svg)](https://docs.ros.org/en/humble/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Demo](#demo)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Technical Approach](#technical-approach)
- [Project Structure](#project-structure)
- [Author](#author)

---

## 🎯 Overview

A complete robotics perception pipeline that processes RGB-D camera and LiDAR data to detect indoor furniture, estimate 3D positions, and visualize objects on occupancy grid maps. Built for the AICI Challenge 2025.

**Completed Challenges:**
- ✅ **Challenge 1:** 3D object detection projected onto occupancy grid maps
- ✅ **Challenge 3:** Multi-environment map alignment

### Target Objects
```
Bathtub | Chair | Couch | Shelf | Table | WC (Toilet)
```

---

## 🎬 Demo

### Challenge 1: Object Detection

<table>
  <tr>
    <td align="center">
      <b>Bathroom</b><br>
      <img src="results/challenge1/bathroom_detections.png" width="400px"><br>
      <i>1 object (WC)</i>
    </td>
    <td align="center">
      <b>Office</b><br>
      <img src="results/challenge1/office_detections.png" width="400px"><br>
      <i>24 objects (22 chairs, 2 couches)</i>
    </td>
  </tr>
</table>

### Challenge 3: Map Alignment

<p align="center">
  <img src="outputs/challenge3/aligned_occupancy_maps.png" width="600px">
  <br>
  <i>Aligned bathroom (green) and office (blue) maps</i>
</p>

---

## ✨ Features

### 🔍 Computer Vision
- **YOLOv8** (COCO) object detection, mapped directly to the target classes
- **Cross-class NMS** per image

### 📐 3D Perception
- **Correct decoding** of ROS `compressedDepth` (32FC1, quantized inverse depth)
- **Pinhole back-projection** of the depth pixels inside each box
- **Full TF chain in the map frame**, interpolated at each image timestamp, including the SLAM `map → odom` correction

### 🧮 Multi-view fusion
- **Greedy grouping** of observations across frames, with a minimum number of sightings
- **Oriented boxes** fitted to each object's floor footprint seen from many viewpoints
- **Overlap resolution** so that no two boxes overlap

### 🗺️ Mapping
- **Map-server pixel conversion** with the bottom-left origin and the row flip
- **Validated against the laser scans**: scan points land on the map's walls

---

## 🏗️ System Architecture

```mermaid
graph LR
    A[ROS2 Bags] -->|read_rosbag.py| B[RGB + Depth + camera pose]
    B -->|det_sample.py| C[2D Detections]
    C -->|localize_objects.py| D[Oriented 3D objects]
    D -->|ch1.py| E[Map PNG + YAML/JSON]
    
    style A fill:#e1f5ff
    style B fill:#fff4e1
    style C fill:#ffe1f5
    style D fill:#e1ffe1
    style E fill:#f5e1ff
```

### Pipeline Stages

| Stage | Input | Output | Key Technology |
|-------|-------|--------|----------------|
| **0. Data Extraction** | ROS2 .db3 files | Synced RGB, depth (m), camera pose in `map` | rosbag2, TF interpolation |
| **1. Detection** | RGB images | 2D bounding boxes | YOLOv8 |
| **2. 3D Localization** | 2D boxes + depth + pose | Oriented 3D boxes in `map` | Pinhole model, multi-view fusion, `minAreaRect` |
| **3. Visualization** | 3D boxes + provided maps | Final PNG + YAML + JSON | Map-server pixel conversion |

---

## 🚀 Installation

### Prerequisites

- Ubuntu 22.04 LTS (or WSL2)
- Python 3.10+
- ROS 2 Humble
- CUDA-capable GPU (recommended)

### Quick Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/aici-challenge.git
cd aici-challenge

# Install Python dependencies
pip install -r requirements.txt

# Install ROS2 dependencies
sudo apt update
sudo apt install ros-humble-rosbag2-py \
                 ros-humble-sensor-msgs-py \
                 ros-humble-cv-bridge

# Download YOLOv8 model (automatic on first run)
python3 -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
```

### Dependencies

```txt
numpy>=1.21.0          # Numerical computing
opencv-python>=4.5.0   # Computer vision
pyyaml>=5.4.0         # Configuration files
tqdm>=4.62.0          # Progress bars
ultralytics>=8.0.0    # YOLOv8
scipy>=1.8.0          # Rotations, TF interpolation
```

---

## 💻 Usage

### Quick Start

Run the complete pipeline with a single command:

```bash
# DATA_DIR holds rosbags/<survey>/ and gridmap/<survey>/<map>.yaml
# WORK_DIR receives the extracted frames (a few GB)
./run_challenge1.sh DATA_DIR WORK_DIR yolov8m.pt
```

### Manual Execution

Run stages individually for development and debugging (after `source /opt/ros/humble/setup.bash`):

```bash
# Stage 0: Extract synced RGB + depth + camera pose in the map frame
python3 src/read_rosbag.py --bag DATA_DIR/rosbags/office --out WORK_DIR/frames/office

# Stage 1: Detect objects with YOLOv8
python3 src/det_sample.py --input WORK_DIR/frames/office --out WORK_DIR/detections/office --model yolov8m.pt

# Stage 2: Fuse detections into oriented 3D objects
python3 src/localize_objects.py --frames WORK_DIR/frames/office \
    --detections WORK_DIR/detections/office/detections.json --out WORK_DIR/objects/office

# Stage 3: Draw on the provided map and write the results
python3 src/ch1.py --survey office --objects WORK_DIR/objects/office/objects.json \
    --map DATA_DIR/gridmap/office/officeroom.yaml --out results/challenge1
```

### Challenge 3: Map Alignment

```bash
python3 src/ch3.py
```

### Output Files

```
results/
└── challenge1/
    ├── <survey>_detections.png    # Oriented boxes on the provided map
    ├── <survey>_detections.yaml   # Class, pose, dimensions, footprint corners
    └── <survey>_detections.json   # Same content as the YAML
outputs/
└── challenge3/
    ├── aligned_occupancy_maps.png
    └── bathroom_office_alignment_transform.json
```

---

## 📊 Results

### Detection Performance

| Survey | Objects | Classes | 3D observations used |
|--------|---------|---------|----------------------|
| **Bathroom** | 1 | WC (1) | 115 |
| **Office** | 24 | Chair (22), Couch (2) | 1656 |

With `--allow-under-table`, the office also keeps its 2 tables, which overlap the chairs pushed under them.

### Quality checks

- ✅ **No overlapping boxes**: the largest pairwise footprint overlap is below 0.0001 m²
- ✅ **Every object centre lies in free map space**: no filtering by cell type is applied, so this is a real check
- ✅ **Plausible sizes**: the typical chair footprint is 0.68 × 0.44 m
- ✅ **Frames verified against the maps**: laser scans land on the map walls (98.8 % bathroom, 83.8 % office)

### Challenge 3: Alignment

- **Translation:** (-2.09m, -7.41m)
- **Rotation:** 0° (maps pre-aligned)
- **Overlap region:** Shared hallway visible

---

## 🔬 Technical Approach

### Depth decoding

The ZED depth topic is `32FC1; compressedDepth`. Its PNG does **not** hold millimetres: it holds quantized inverse depth, with two constants `A` and `B` in a 12-byte header before the PNG.

```python
raw = A / depth + B        # how the codec encodes
depth = A / (raw - B)      # how src/common.py decodes (A = 10100, B = -1009 here)
```

### Camera pose

Each frame's camera pose is looked up in the `map` frame at the image timestamp:

```
map → odom → base_footprint → base_link → zed_camera_link → … → zed_left_camera_optical_frame
```

The `map → odom` link is the SLAM drift correction. Skipping it costs up to 0.6 m and 18° of yaw in the office survey. As a check, laser scans placed through this chain land on the provided maps' walls:

| Method | Bathroom scan points within 5 cm of a wall | Office |
|---|---|---|
| Full chain in `map`, row flip | **98.8 %** | **83.8 %** |
| No row flip | 11.7 % | 14.5 % |
| `odom` frame only | 67.2 % | 32.1 % |

### 3D localization

For each 2D box, the depth pixels inside it are back-projected with the pinhole model and moved into the map frame:

```python
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
P_map = T_map_cam @ [X, Y, Z, 1]
```

Points near the floor or above 2 m are dropped. Then only points within a class-specific depth range behind the object's front surface are kept, which removes the wall seen behind or through chairs and tables. Boxes touching the image's left or right edge are skipped because they show only part of the object.

### Multi-view fusion

| Step | Method |
|---|---|
| Grouping | Greedy grouping around running centres with a per-class radius (Chair 0.45 m, WC 0.5 m, Table/Couch 0.9 m). Unlike single-linkage clustering, a row of chairs does not chain into one object. |
| Noise rejection | An object must be seen in at least 3 frames. |
| Oriented box | The group's points from all viewpoints are projected onto the floor. Cells seen by at least two observations are kept, and `cv2.minAreaRect` fits the oriented footprint. |
| Overlaps | Same-class boxes that overlap strongly are merged. Small overlaps shrink the weaker box. Otherwise the weaker box is dropped. The final boxes do not overlap. |

### Map drawing

ROS map-server images have their origin at the **bottom-left** corner, while image row 0 is the **top**. A map point converts to pixels as:

```python
col = (x - origin_x) / resolution
row = height - (y - origin_y) / resolution
```

### Class mapping

| COCO class | Target class |
|---|---|
| `chair` | Chair |
| `couch` | Couch |
| `dining table` | Table |
| `toilet` | WC |

COCO has no bathtub or shelf class, so these are not detected. Earlier versions guessed them from `book`, `bed` or `sink` boxes, which produced false objects.

---

## 📁 Project Structure

```
├── README.md
├── run_challenge1.sh            # Full Challenge 1 pipeline for every survey
├── src/
│   ├── common.py                # Bag reading, TF buffer, depth decoding, map coordinates
│   ├── read_rosbag.py           # Stage 0: synced RGB + depth + camera pose
│   ├── det_sample.py            # Stage 1: YOLOv8 detection
│   ├── localize_objects.py      # Stage 2: multi-view fusion into oriented 3D boxes
│   ├── ch1.py                   # Stage 3: draw on the map, write PNG/YAML/JSON
│   └── ch3.py                   # Challenge 3 (see Known Limitations)
├── results/
│   └── challenge1/              # Final Challenge 1 results per survey
└── outputs/
    └── challenge3/
```

## 🎓 Key Learnings

### Computer Vision
- Depth-based 3D estimation from 2D detections
- Multi-modal sensor fusion (RGB-D + LiDAR)
- Robust filtering strategies for real-world data

### Robotics
- ROS2 bag processing and topic extraction
- TF transformation trees and coordinate frames
- Occupancy grid mapping from point clouds

### Machine Learning
- Transfer learning with pretrained models (YOLOv8)
- Density-based clustering for spatial data
- Handling class imbalance in detection

### Software Engineering
- Modular pipeline architecture
- Separation of concerns (4 independent stages)
- Intermediate validation and checkpoints

---

## 🛠️ Design Decisions

### Why YOLOv8 Medium?

**Trade-off Analysis:**

| Model | mAP | Speed | Memory | Decision |
|-------|-----|-------|--------|----------|
| Nano | 37.3 | 1.5ms | 6MB | ❌ Too inaccurate |
| Small | 44.9 | 2.5ms | 21MB | ⚠️ Good for real-time |
| **Medium** | **50.2** | **4.5ms** | **50MB** | ✅ **Selected** |
| Large | 52.9 | 6.5ms | 88MB | ⚠️ Diminishing returns |

**Rationale:** Best balance of accuracy and speed for indoor furniture

### Why Separate Files?

**4 independent scripts instead of 1 monolith:**

- ✅ **Modularity:** Each stage has single responsibility
- ✅ **Reusability:** Components work independently
- ✅ **Debugging:** Test stages in isolation
- ✅ **Efficiency:** Skip stages during development
- ✅ **Parallelization:** Process bathroom/office concurrently

### Why Provided Maps?

**Generated vs. Provided:**

| Aspect | Generated (Depth) | Provided (SLAM) | Decision |
|--------|------------------|-----------------|----------|
| Coverage | Partial (FOV limited) | Complete | ✅ SLAM |
| Quality | Noisy | Clean | ✅ SLAM |
| Accuracy | ~5cm error | <1cm error | ✅ SLAM |
| Metadata | Manual | Included | ✅ SLAM |

**Outcome:** Use provided maps for final output, generate maps only for debugging

---

## ⚠️ Known Limitations

### Detection
- **Bathtub and Shelf:** COCO has no such classes, so they are not detected
- **Tables:** with the strict no-overlap rule, tables surrounded by chairs are dropped. Use `--allow-under-table` to keep them
- **Long couch against a window:** the right-hand office couch box is wider than the real couch, because the window and wall behind it are hard to separate from it
- **Occlusion and range:** depth is trusted only up to 3.5 m, so objects seen only from far away are missed

### System
- **Static assumption:** furniture must stay in place during the survey
- **Frame sampling:** every 2nd synchronized frame is used
- **Data:** the challenge describes 2 surveys per environment, but only one survey per environment was available here

### Challenge 3
- **No rotation:** Assumes maps share orientation (works for this dataset)
- **2D alignment:** No vertical (Z-axis) consideration

### Future Improvements

- [ ] Fine-tune YOLOv8 on custom indoor furniture dataset
- [ ] Add instance segmentation for pixel-level boundaries
- [ ] Implement ICP for full 6-DOF map alignment
- [ ] Support multi-camera fusion
- [ ] Add real-time processing mode



## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**Sai Akash**

Robotics & Computer Vision | 	M.sc Autonomy Technologies

- GitHub: [sai-akash](https://github.com/sai-akash)
- LinkedIn: https://www.linkedin.com/in/saiakash-as/
- Email: saiakash97058@gmail.com
---

## 🙏 Acknowledgments

- **YOLOv8:** [Ultralytics](https://github.com/ultralytics/ultralytics) team
- **ROS2:** [Open Robotics](https://www.openrobotics.org/)
- **AICI Challenge:** Challenge organizers for the dataset and problem statement
- **Libraries:** NumPy, OpenCV, scikit-learn communities


---

<p align="center">
  <b>⭐ Star this repo if you find it helpful!</b>
  <br><br>
  Made with ❤️ for AICI Challenge 2025
  <br>
  <sub>Last updated: November 2025</sub>
</p>
