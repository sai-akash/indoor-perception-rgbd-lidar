# 🤖 AICI Indoor Perception Challenge

**Autonomous Indoor Object Detection and Mapping System**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![ROS2 Humble](https://img.shields.io/badge/ROS2-Humble-brightgreen.svg)](https://docs.ros.org/en/humble/)
[![YOLO26](https://img.shields.io/badge/YOLO26%20%2B%20YOLOE-Ultralytics-orange.svg)](https://github.com/ultralytics/ultralytics)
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
- ✅ **Challenge 3:** Registration of two surveys of the same environment. Only one recording per environment was provided, so each was split into two partial surveys (see below)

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
      <i>3 objects (Bathtub, Shelf, WC)</i>
    </td>
    <td align="center">
      <b>Office</b><br>
      <img src="results/challenge1/office_detections.png" width="400px"><br>
      <i>30 objects (23 chairs, 2 couches, 5 shelves)</i>
    </td>
  </tr>
</table>

### Challenge 3: Map Registration

<table>
  <tr>
    <td align="center">
      <b>Office</b><br>
      <img src="results/challenge3/office_aligned.png" width="400px"><br>
      <i>Rotation 101.6°, error 1.2 cm / 0.04°</i>
    </td>
    <td align="center">
      <b>Bathroom</b><br>
      <img src="results/challenge3/bathroom_aligned.png" width="400px"><br>
      <i>Rotation −111.9°, error 1.3 cm / 0.13°</i>
    </td>
  </tr>
</table>

---

## ✨ Features

### 🔍 Computer Vision
- **YOLO26** (COCO) for Chair, Couch, Table and WC
- **YOLOE prompt-free** (open vocabulary, ~4.6k names) for Bathtub and Shelf, which COCO lacks
- **Lookalike flags**: boxes the open-vocabulary model calls "tripod", "easel" etc. are recorded per object
- **Cross-class NMS** per image

### 📡 LiDAR
- **Geometric bathtub rule** on the accumulated Livox point clouds: a long panel that is solid to the floor, with a rim at 0.4–0.7 m, nothing above it, and a wall behind a basin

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
| **1. Detection** | RGB images | 2D bounding boxes | YOLO26 + YOLOE |
| **1b. Bathtub rule** | LiDAR clouds + map | Bathtub boxes | Height profile per 5 cm cell |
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

# Models are downloaded automatically on first run:
#   yolo26m.pt (COCO) and yoloe-11l-seg-pf.pt (prompt-free, no CLIP install needed)
```

### Dependencies

```txt
numpy>=1.21.0          # Numerical computing
opencv-python>=4.5.0   # Computer vision
pyyaml>=5.4.0         # Configuration files
tqdm>=4.62.0          # Progress bars
ultralytics>=8.4.0    # YOLO26 and YOLOE
scipy>=1.8.0          # Rotations, TF interpolation
```

---

## 💻 Usage

### Quick Start

Run the complete pipeline with a single command:

```bash
# DATA_DIR holds rosbags/<survey>/ and gridmap/<survey>/<map>.yaml
# WORK_DIR receives the extracted frames (a few GB)
./run_challenge1.sh DATA_DIR WORK_DIR            # yolo26m.pt + yoloe-11l-seg-pf.pt
```

### Manual Execution

Run stages individually for development and debugging (after `source /opt/ros/humble/setup.bash`):

```bash
# Stage 0: Extract synced RGB + depth + camera pose in the map frame
python3 src/read_rosbag.py --bag DATA_DIR/rosbags/office --out WORK_DIR/frames/office

# Stage 1: Detect objects (YOLO26 for COCO classes, YOLOE for Bathtub/Shelf)
python3 src/det_sample.py --input WORK_DIR/frames/office --out WORK_DIR/detections/office \
    --model yolo26m.pt --open-vocab yoloe-11l-seg-pf.pt

# Stage 1b: Bathtubs from the LiDAR
python3 src/bathtub_rule.py --bag DATA_DIR/rosbags/office \
    --map DATA_DIR/gridmap/office/officeroom.yaml --out WORK_DIR/bathtubs/office

# Stage 2: Fuse detections into oriented 3D objects
python3 src/localize_objects.py --frames WORK_DIR/frames/office \
    --detections WORK_DIR/detections/office/detections.json --map DATA_DIR/gridmap/office/officeroom.yaml \
    --extra-objects WORK_DIR/bathtubs/office/bathtubs.json --out WORK_DIR/objects/office

# Stage 3: Draw on the provided map and write the results
python3 src/ch1.py --survey office --objects WORK_DIR/objects/office/objects.json \
    --map DATA_DIR/gridmap/office/officeroom.yaml --out results/challenge1
```

### Challenge 3: Map Registration

```bash
# Builds two partial survey maps per environment from the laser scans and registers them
./run_challenge3.sh DATA_DIR

# Or register any two map_server maps directly
python3 src/ch3.py --name office --map-a survey1.yaml --map-b survey2.yaml --out results/challenge3
```

### Output Files

```
results/
└── challenge1/
    ├── <survey>_detections.png    # Oriented boxes on the provided map
    ├── <survey>_detections.yaml   # Class, pose, dimensions, footprint corners
    └── <survey>_detections.json   # Same content as the YAML
└── challenge3/
    ├── <env>_transform.json / .yaml   # T_A_B, rotation, translation, fit quality, error vs truth
    ├── <env>_aligned.png              # Survey 1 (green) and survey 2 (blue) in survey 1's frame
    └── maps/<env>/survey{1,2}/        # The partial survey maps (PGM + YAML) and their truth.json
```

---

## 📊 Results

### Detection Performance

| Survey | Objects | Classes | 3D observations used |
|--------|---------|---------|----------------------|
| **Bathroom** | 3 | Bathtub (1, LiDAR rule), Shelf (1), WC (1) | 143 |
| **Office** | 30 | Chair (23), Couch (2), Shelf (5) | 1751 |

With `--allow-under-table`, the office also keeps 1 table, which overlaps the chairs pushed under it. YOLO26 detects tables less often than YOLOv8m did (20 boxes against 40), so only one table gathers enough sightings.

### Quality checks

- ✅ **No overlapping boxes**: the largest pairwise footprint overlap is below 0.0001 m²
- ✅ **Object centres in explored space**: 30 of 33 centres lie in free cells. Two shelves sit on occupied cells along walls, and the bathtub's centre lies in its basin, which the map marks unknown. No filtering by cell type is applied
- ✅ **Each object records its source** (`yolo26m`, `yoloe-11l-seg-pf` or `lidar_shape_rule`) and its `lookalike_share`
- ✅ **Frames verified against the maps**: laser scans land on the map walls (98.8 % bathroom, 83.8 % office)

### Challenge 3: Registration

The challenge describes two surveys per environment, but only one recording per environment was provided. Each recording was split in time into two partial surveys, and each part was mapped in its own frame, with the robot's first pose as origin, like a separate survey. Both parts come from one SLAM session, so the true transform is known and the error can be measured. The registration never reads it.

| Environment | Survey 1 | Survey 2 | Found rotation | Translation error | Rotation error | Inliers |
|---|---|---|---|---|---|---|
| Office | 0–431 s (north part) | 581–991 s (south part), after a 2.5-minute recording pause | 101.62° | 1.2 cm | 0.04° | 84 % |
| Bathroom | 0–146 s | 147–293 s | −111.89° | 1.3 cm | 0.13° | 97 % |

Cross-check against the provided maps (1.5 cm resolution, built by a different mapper, in the SLAM frame): all four partial surveys register within 4 cm and 0.3°.

The "truth" is the SLAM system's own estimate of where the two parts are, so these errors measure agreement with SLAM, not with a surveyed ground truth.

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

### Map registration (Challenge 3)

1. **Walls as points:** the occupied cells of both maps become 2D points in metres, each in its own map frame.
2. **Global search:** for every rotation of map B in 1° steps, its walls are rasterized at 5 cm and cross-correlated (FFT) with a smoothed wall image of map A. The correlation peak gives the best translation for that rotation. The best rotation is refined in 0.1° steps. No initial guess is needed.
3. **ICP refinement:** each B wall point is matched to its nearest A wall point, the closest 80 % are kept, and the rigid transform is solved in closed form (SVD), with a shrinking match distance.
4. **Quality:** the share of B wall points within 10 cm of an A wall, counted where map A observed space, plus the score of the best rotation more than 10° away. Each pair takes under 3 s.

### Class mapping

| Target class | Source | Names |
|---|---|---|
| Chair | YOLO26 (COCO) | `chair` |
| Couch | YOLO26 (COCO) | `couch` |
| Table | YOLO26 (COCO) | `dining table` |
| WC | YOLO26 (COCO) | `toilet` |
| Bathtub | YOLOE + LiDAR rule | `bath`, `tub`, `jacuzzi` |
| Shelf | YOLOE | `shelf`, `bookshelf`, `bookcase`, `shelve` |

### Why two detectors

COCO has no bathtub, shelf or tripod class. A COCO model can only answer "chair" or "nothing" for a camera tripod, and its splayed legs drive the "chair" answer: hiding the legs dropped YOLOv8m's chair score from 0.71 to 0.01. YOLO26 no longer calls this tripod a chair, and finds more real chairs than YOLOv8m at the same speed.

YOLOE's prompt-free model has a vocabulary of ~4.6k names, including bathtub and shelf. It is not used for the COCO classes: it missed the wall-hung WC that YOLO26 found in 121 frames.

YOLOE also names lookalikes such as "tripod" or "easel". Using that to drop chair boxes was tested and rejected: on the office survey, it removed about 12 real white chairs with thin metal legs for 5 real stands. The label is kept per object as `lookalike_share`, and `--veto-share` can drop objects by it.

### Bathtub rule (LiDAR)

The ZED camera is nearly blind to a glossy white tub: stereo matching needs texture, and the bathroom tub panel got ~100× fewer depth points than a plain wall. The Livox LiDAR (21.5 cm above the floor, −7° to +52° elevation) does not need texture. `src/bathtub_rule.py` accumulates all its points in the map frame and marks 5 cm cells that are solid down to the floor, with a top between 0.4 and 0.7 m and almost nothing above 0.75 m. A tub is a continuous run of such cells at least 1.2 m long, with a wall found 0.5–1.0 m behind it. The basin between panel and wall completes the oriented box.

---

## 📁 Project Structure

```
├── README.md
├── run_challenge1.sh            # Full Challenge 1 pipeline for every survey
├── src/
│   ├── common.py                # Bag reading, TF buffer, depth decoding, map coordinates
│   ├── read_rosbag.py           # Stage 0: synced RGB + depth + camera pose
│   ├── det_sample.py            # Stage 1: YOLO26 + YOLOE detection
│   ├── bathtub_rule.py          # Stage 1b: bathtubs from the LiDAR
│   ├── localize_objects.py      # Stage 2: multi-view fusion into oriented 3D boxes
│   ├── ch1.py                   # Stage 3: draw on the map, write PNG/YAML/JSON
│   ├── scan_map.py              # Challenge 3: occupancy grid from part of a bag's laser scans
│   └── ch3.py                   # Challenge 3: map registration (rotation search + FFT correlation + ICP)
├── run_challenge3.sh            # Challenge 3 pipeline
└── results/
    ├── challenge1/              # Final Challenge 1 results per survey
    └── challenge3/              # Transforms, overlay images and partial survey maps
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

### Why YOLO26 Medium?

Measured on the office survey (CPU):

| Model | Tripod called a chair (of 25 frames) | Clear real chairs found (of 150) | s/image |
|---|---|---|---|
| YOLOv8n | 8 | 93 | 0.04 |
| YOLOv8m | 25 | 150* | 0.20 |
| YOLO11m | 4 | 147 | 0.19 |
| **YOLO26m** | **0** | **148** | **0.20** |

\* The 150 chairs were picked from YOLOv8m's own confident boxes, which favours it.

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
- **Stands as chairs:** a drum hi-hat stand and an exercise bike are still mapped as chairs in the office. The lookalike veto is off by default because it removed more real chairs than stands
- **Bathtub seen only through a doorway:** the office survey glimpses a tub ~3.2 m away in a room it never enters. The LiDAR sees only ~0.4 m of its panel, below the rule's 1.2 m minimum, so it is not mapped
- **Bathtub rule thresholds** were tuned on these two surveys only
- **Tables:** with the strict no-overlap rule, tables surrounded by chairs are dropped. Use `--allow-under-table` to keep them
- **Long couch against a window:** the right-hand office couch box is wider than the real couch, because the window and wall behind it are hard to separate from it
- **Occlusion and range:** depth is trusted only up to 3.5 m, so objects seen only from far away are missed

### System
- **Static assumption:** furniture must stay in place during the survey
- **Frame sampling:** every 2nd synchronized frame is used
- **Data:** the challenge describes 2 surveys per environment, but only one survey per environment was available here

### Challenge 3
- **Self-made surveys:** the second survey of each environment was not provided, so both surveys come from one recording. Real separate surveys would also differ in furniture, people and SLAM drift
- **2D rigid transform only:** no scale, no vertical offset
- **Needs overlap:** the method relies on walls seen in both maps. The `ambiguity_ratio` in the output flags near-ties between different rotations

### Future Improvements

- [ ] Fine-tune a detector on indoor furniture seen from a low viewpoint
- [ ] Add instance segmentation for pixel-level boundaries
- [ ] Run the registration on real second surveys when available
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
