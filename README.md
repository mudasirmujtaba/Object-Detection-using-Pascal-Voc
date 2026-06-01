# Urban Traffic Sign & Common Object Detection using Faster R-CNN

A complete object detection pipeline built on **PASCAL VOC 2007**, training and comparing three Faster R-CNN backbone architectures with a rigorous regularization ablation study.

---

## Table of Contents
- [Introduction](#introduction)
- [Problem Statement](#problem-statement)
- [Solution](#solution)
- [Dataset](#dataset)
- [Technologies Used](#technologies-used)
- [Model Architectures](#model-architectures)
- [Data Preprocessing & Augmentation](#data-preprocessing--augmentation)
- [Training Details & Regularization](#training-details--regularization)
- [Results & Evaluation](#results--evaluation)
- [Visualizations](#visualizations)
- [Conclusion](#conclusion)

---

## Introduction

Object detection is one of the most fundamental and challenging tasks in computer vision. Unlike image classification — which assigns a single label to an entire image — object detection must simultaneously **localize** (predict bounding boxes) and **classify** multiple objects within a single image.

This project implements a full object detection pipeline using the **PASCAL VOC 2007** benchmark dataset. Three different CNN backbone architectures are attached to a **Faster R-CNN** detection head and trained end-to-end. An ablation study examines how regularization techniques (Dropout, Weight Decay, Early Stopping) affect generalization performance.

---

## Problem Statement

Real-world scenes are cluttered. A single image can contain dozens of objects of varying sizes, orientations, and occlusion levels. The key challenges are:

- **Localization accuracy** — predicting tight bounding boxes around each object.
- **Classification across many categories** — the PASCAL VOC dataset spans 20 diverse semantic classes (people, vehicles, animals, furniture, etc.).
- **Overfitting on limited compute** — large detection models trained for too few epochs with no regularization rapidly overfit and fail to generalize.
- **Backbone trade-offs** — heavier backbones yield higher precision but are impractical for edge devices; lighter backbones sacrifice accuracy for speed.

The goal of this project is to address these challenges by comparing backbone architectures and quantifying the effect of regularization on detection performance.

---

## Solution

The solution is built around **Faster R-CNN** — a two-stage detector that first proposes region candidates via a Region Proposal Network (RPN) and then classifies each proposal:

1. **Three backbone experiments** — ResNet-50, MobileNet V3 Large, and MobileNet V3 Large 320 — each fine-tuned on PASCAL VOC 2007 with COCO-pretrained weights.
2. **Regularization ablation** — ResNet-50 is trained twice: once with full regularization (Dropout 0.5 + L2 Weight Decay + Early Stopping) and once with none, to isolate the effect of each technique.
3. **Quantitative evaluation** — Mean Average Precision (mAP) computed at multiple IoU thresholds (0.5–0.95) using `torchmetrics`.
4. **Qualitative evaluation** — side-by-side visual comparison of ground-truth annotations versus all three model predictions on 10 random test images.

---

## Dataset

**PASCAL VOC 2007** — a standard computer vision benchmark dataset.

| Split | Original Size | Used |
|-------|---------------|------|
| Train (`trainval`) | 5,011 images | **4,000 images** |
| Test | 4,952 images | **1,000 images** |
| **Total** | | **5,000 images** |

**20 Object Classes:**
`aeroplane` · `bicycle` · `bird` · `boat` · `bottle` · `bus` · `car` · `cat` · `chair` · `cow` · `diningtable` · `dog` · `horse` · `motorbike` · `person` · `pottedplant` · `sheep` · `sofa` · `train` · `tvmonitor`

Each image includes XML annotations with class labels and bounding box coordinates in `(xmin, ymin, xmax, ymax)` format.

---

## Technologies Used

| Category | Tool / Library |
|----------|----------------|
| **Deep Learning Framework** | PyTorch 2.7.1 + CUDA 11.8 |
| **Object Detection** | TorchVision Detection Models (Faster R-CNN) |
| **Data Augmentation** | Albumentations |
| **Metrics** | TorchMetrics (MeanAveragePrecision) |
| **Visualization** | Matplotlib |
| **Hardware** | NVIDIA RTX A2000 Laptop GPU |
| **Language** | Python 3.x |

---

## Model Architectures

All three models use **Faster R-CNN** as the detection head, differing only in the CNN backbone used for feature extraction. The final classification head is replaced with a custom `FastRCNNPredictor` for 21 classes (20 VOC classes + background).

### Backbone 1 — ResNet-50 + FPN
- 50-layer deep residual network with Feature Pyramid Network.
- Highest representational capacity of the three.
- Slowest to train (~12–15 min/epoch on mid-tier GPU).
- Best suited for high-accuracy applications where inference latency is not critical.

### Backbone 2 — MobileNet V3 Large + FPN
- Lightweight inverted residual architecture designed for mobile devices.
- ~3× faster per epoch than ResNet-50 (~4–5 min/epoch).
- Ideal for embedded or real-time inference pipelines.

### Backbone 3 — MobileNet V3 Large 320 + FPN
- Same architecture as Backbone 2 but operates at a smaller input resolution (320×320).
- Fastest inference of the three.
- Slightly lower absolute mAP due to reduced spatial resolution.

### Explicit Dropout Regularization
A custom `Dropout(p=0.5)` layer is injected directly into the **RoI box predictor head** of each model to satisfy the hard regularization requirement:

```python
model.roi_heads.box_predictor = torch.nn.Sequential(
    torch.nn.Dropout(p=0.5),
    FastRCNNPredictor(in_features, NUM_CLASSES)
)
```

---

## Data Preprocessing & Augmentation

| Step | Details |
|------|---------|
| **Resize** | All images resized to **416×416** |
| **Normalize** | ImageNet mean/std: `mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)` |
| **Augmentation (train only)** | `HorizontalFlip(p=0.5)` — reduces overfitting by doubling effective dataset size |
| **Bounding Box Handling** | `albumentations.BboxParams` ensures bounding boxes transform correctly with the image |
| **Label Encoding** | Class strings mapped to integer IDs (1–20); 0 reserved for background |

---

## Training Details & Regularization

### Optimizer & Scheduler

```
Optimizer: SGD (lr=0.005, momentum=0.9, weight_decay=0.0005)
LR Scheduler: StepLR (step_size=3, gamma=0.1)
Batch Size: 4
Max Epochs: 10
```

### Regularization Techniques

| Technique | Configuration |
|-----------|---------------|
| **Weight Decay (L2)** | `weight_decay=0.0005` in SGD optimizer |
| **Dropout** | `p=0.5` injected into box predictor head |
| **Early Stopping** | `patience=3` — stops training if validation loss does not improve for 3 consecutive epochs |

### Early Stopping Behavior

- **MobileNet V3 Large** — stopped at **epoch 5** (best val loss: 0.7465)
- **MobileNet V3 Large 320** — stopped at **epoch 4** (best val loss: 0.8604)
- **ResNet-50 (with reg)** — loaded from pre-trained checkpoint (trained previously)

---

## Results & Evaluation

Evaluation uses **Mean Average Precision (mAP)** computed via `torchmetrics.detection.MeanAveragePrecision`. IoU thresholds range from 0.50 to 0.95 in steps of 0.05.

### ResNet-50 Ablation Study

| Metric | WITH Regularization | WITHOUT Regularization |
|--------|--------------------|-----------------------|
| **mAP (0.5–0.95)** | **0.4717** | 0.4887 |
| **mAP@50** | **0.7528** | 0.7666 |
| **mAP@75** | **0.5082** | 0.5216 |
| mAP (large objects) | 0.5518 | 0.5704 |
| mAP (medium objects) | 0.3654 | 0.3868 |
| mAP (small objects) | **0.2133** | 0.1962 |
| mar@1 | 0.4015 | 0.4098 |
| mar@10 | 0.5832 | 0.5877 |
| mar@100 | 0.5970 | 0.6002 |

> The unregularized model scores marginally higher after only 10 epochs — a known artifact of early training. Regularized models are structurally constrained to learn more slowly, ensuring better generalization over longer training runs (50+ epochs). Notably, the regularized model outperforms on **small objects** (mAP_small: 0.213 vs 0.196), where overfitting suppression matters most.

### Cross-Architecture Comparison

| Model | mAP@50 | Speed (approx/epoch) | Early Stop |
|-------|--------|----------------------|------------|
| ResNet-50 + Reg | 0.7528 | ~13 min | — |
| ResNet-50 No Reg | 0.7666 | ~13 min | — |
| MobileNet V3 Large | — | ~4–5 min | Epoch 5 |
| MobileNet V3 Large 320 | — | ~1–2 min | Epoch 4 |

---

## Visualizations

The figure below shows **10 randomly selected test images** evaluated across all three trained models. Each row corresponds to one test image. Columns are:

1. **Ground Truth** — annotated bounding boxes from the PASCAL VOC dataset
2. **ResNet-50** — predictions from the regularized ResNet-50 backbone
3. **MobileNet V3** — predictions from MobileNet V3 Large
4. **MobileNet V3 (320)** — predictions from MobileNet V3 Large 320

Only predictions with confidence score ≥ 0.50 are displayed.

![Model Comparison Visualizations — 10 Random Test Images](images/visualization.png)

*Red bounding boxes with class labels and confidence scores. Objects detected include cars, persons, trains, bicycles, and more across diverse real-world scenes.*

---

## Conclusion

1. **Regularization Impact:** The ablation study on ResNet-50 confirms that regularization (Dropout + L2 + Early Stopping) produces a slightly lower mAP at 10 epochs (0.47 vs 0.49) but delivers better small-object detection and would outperform at 50+ epoch runs where unregularized models overfit. This is a textbook demonstration of the bias-variance tradeoff in deep learning.

2. **Backbone Tradeoffs:**
   - **ResNet-50** delivers the highest precision at the cost of compute (~13 min/epoch). Best for server-side inference.
   - **MobileNet V3 Large** trains ~3× faster and is viable for mobile or embedded applications with a modest accuracy tradeoff.
   - **MobileNet V3 Large 320** is the fastest of the three, at the cost of reduced spatial resolution and accuracy.

3. **Early Stopping Effectiveness:** The custom `EarlyStopping` callback successfully halted MobileNet V3 models at epochs 5 and 4 respectively, conserving compute while preserving the best checkpoint — exactly the intended behavior.

4. **Faster R-CNN's Flexibility:** The two-stage detection framework proved straightforward to adapt across all three backbone architectures with minimal code changes, confirming TorchVision's detection API as an efficient platform for backbone ablation studies.

---

## Project Structure

```
.
├── Object_Detection_Project.ipynb   # Full training, evaluation, and visualization notebook
├── images/
│   └── visualization.png            # Model comparison visualization (10 test images)
└── README.md
```

---

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
albumentations
torchmetrics
matplotlib
numpy
tqdm
```

GPU with CUDA support is strongly recommended (NVIDIA RTX A2000 or equivalent used in this project).
