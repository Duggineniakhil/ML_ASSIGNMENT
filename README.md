# Object Detection + Distance Estimation for Robot Navigation

This project detects navigation-relevant objects (**cones, barriers, stop signs**, plus traffic signs, people and cars), estimates each one's distance from the camera using geometry, and compares model versions optimized for edge hardware.

Detected boxes are labelled like this:

```
Cone, 1.5m
Stop Sign, 3.2m
```

## Project layout

```
configs/
  classes.yaml        master class list (index = training class id)
  camera.yaml         intrinsics, camera height, real object sizes
  sources.yaml        which datasets to merge and how their classes map
src/
  data/               convert_bdd.py, merge_datasets.py, pseudo_label.py
  detection/          train.py (transfer learning), infer.py (detect + distance + draw)
  distance/           estimator.py (pinhole and ground-plane geometry)
  optimize/           prune.py, export.py (ONNX / OpenVINO / INT8 / TensorRT), benchmark.py
  viz/                draw.py
  extras/             birdseye.py (homography)
notebooks/
  kaggle_train.ipynb  end-to-end GPU run on Kaggle
tests/                unit tests for the distance geometry
results/              benchmark CSV, sample images, training plots
weights/              trained checkpoints
```

## Setup

```bash
pip install -r requirements.txt
```

Training needs an NVIDIA GPU, so it runs on Kaggle (`notebooks/kaggle_train.ipynb`). Inference and CPU benchmarks run locally.

## 1. Data

**BDD100K has no cone, barrier or stop-sign classes.** Its detection labels only have a generic `traffic sign`, so the training set is built from several sources:

| Class | Source |
|---|---|
| traffic_sign, person, car | [BDD100K, YOLO-format Kaggle copy](https://www.kaggle.com/datasets/a7madmostafa/bdd100k-yolo) (subsampled: 6k train / 1k val) |
| stop_sign | Pseudo-labelled in BDD images with a COCO-pretrained YOLO (COCO class 11) |
| cone | [TrafficConeDetection](https://universe.roboflow.com/trafficconedetect/trafficconedetection), Roboflow Universe, CC BY 4.0 |
| barrier | [road block](https://universe.roboflow.com/wong-yong-jun/road-block), Roboflow Universe, CC BY 4.0 |

`merge_datasets.py` remaps every source's class names onto `configs/classes.yaml`, links the images into one folder and writes `data.yaml`.

```bash
python -m src.data.merge_datasets --config configs/sources.yaml
python -m src.data.pseudo_label --dataset datasets/nav
```

**Known issue:** each source only labels its own classes. For example, a cone visible in a BDD image is unlabeled, which teaches the model that cones can be background. Pseudo-labelling fixes this for stop signs. The same idea could be applied to cones with the trained model (self-training).

## 2. Detection (transfer learning)

The base model is a COCO-pretrained **YOLO11n**, fine-tuned on the merged dataset. The pretrained backbone already extracts general features (edges, shapes, colours), so only a short fine-tune is needed.

```bash
python -m src.detection.train --data datasets/nav/data.yaml --model yolo11n.pt --epochs 50 --device 0
python -m src.detection.infer --weights weights/yolo11n_nav.pt --source path/to/images --out results/infer
```

| Model | mAP@50 | mAP@50-95 | Epochs |
|---|---|---|---|
| yolo11n (fine-tuned) | _TBD_ | _TBD_ | _TBD_ |
| yolo11s (fine-tuned) | _TBD_ | _TBD_ | _TBD_ |

## 3. Distance estimation

The camera is modelled as a pinhole. A 3D point (X, Y, Z) projects to pixel coordinates

$$u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y$$

**Focal length in pixels.** $f_{px} = f_{mm} / \text{pixel size}_{mm}$, or from the horizontal field of view, $f_{px} = \dfrac{W/2}{\tan(\text{HFOV}/2)}$. The default is HFOV = 70° at 1280×720, which gives $f \approx 914$ px. If the image is resized, $f$ is scaled by the same factor.

**Method A: known object size.** An object of real height $H$ spanning $h$ pixels:

$$Z = \frac{f_y \cdot H}{h}$$

| Object | Real size used |
|---|---|
| Cone | 0.70 m tall (standard 28 in cone) |
| Barrier | 1.00 m tall |
| Stop sign | 0.75 m wide (30 in octagon; width avoids the pole) |
| Person / car | 1.70 m / 1.50 m tall |

**Method B: ground plane.** The camera sits at height $H_c$ and looks level over a flat road. A point on the road at depth $Z$ lies $Y = H_c$ below the optical axis, so it appears $\Delta v = v_{bottom} - v_{horizon} = f_y H_c / Z$ pixels below the horizon:

$$Z = \frac{f_y \cdot H_c}{v_{bottom} - v_{horizon}}$$

This only works for objects that stand on the road, so it is not used for signs.

**Auto mode (default).** Method A is used unless the box touches the top or bottom of the image. A cut-off box is shorter than the real object, so Method A would overestimate the distance; Method B is used for those boxes instead.

**Label.** The label shows the range on the ground plane, $\sqrt{X^2 + Z^2}$, where $X = (u - c_x) Z / f_x$ is the sideways offset.

**Error sources:**
- Real sizes vary (cones come in 0.45 to 0.9 m).
- Loose bounding boxes.
- Unknown BDD intrinsics.
- Road slope and camera pitch (Method B).
- Partly hidden objects.

Calibrating the camera (`cv2.calibrateCamera`) and setting `focal_px` would remove the largest error.

## 4. Optimization for edge devices

```bash
python -m src.optimize.prune --weights weights/yolo11n_nav.pt --amount 0.3
python -m src.optimize.export --weights weights/yolo11n_nav.pt --formats onnx openvino openvino_int8
python -m src.optimize.benchmark --models weights/yolo11n_nav.pt weights/yolo11n_nav.onnx \
    weights/yolo11n_nav_openvino_model weights/yolo11n_nav_int8_openvino_model \
    --images datasets/nav/images/val --device cpu --data datasets/nav/data.yaml --tag laptop-cpu
```

| Variant | Device | Size (MB) | FPS | mAP@50 |
|---|---|---|---|---|
| PyTorch FP32 | GPU (T4) | _TBD_ | _TBD_ | _TBD_ |
| PyTorch FP16 | GPU (T4) | _TBD_ | _TBD_ | _TBD_ |
| TensorRT FP16 | GPU (T4) | _TBD_ | _TBD_ | _TBD_ |
| PyTorch FP32 | CPU | _TBD_ | _TBD_ | _TBD_ |
| ONNX Runtime FP32 | CPU | _TBD_ | _TBD_ | _TBD_ |
| OpenVINO FP32 | CPU | _TBD_ | _TBD_ | _TBD_ |
| OpenVINO INT8 | CPU | _TBD_ | _TBD_ | _TBD_ |
| Pruned 30% | CPU | _TBD_ | _TBD_ | _TBD_ |
| yolo11s (heavier backbone) | CPU / GPU | _TBD_ | _TBD_ | _TBD_ |

Before/after samples are in `results/samples/<machine>/`.

**Notes:**
- Unstructured pruning zeroes weights but keeps dense tensors. It shows the accuracy cost and a smaller compressed size, but no FPS gain on standard runtimes.
- INT8 quantization and the lighter backbone are the changes that actually make the model faster.

## 5. Extra credit

### Disparity to depth (epipolar geometry)

Take two identical, rectified cameras a baseline $B$ apart. A point at depth $Z$ projects to $x_L = f X / Z$ in the left image and $x_R = f (X - B) / Z$ in the right image. Their difference is the disparity:

$$d = x_L - x_R = \frac{f B}{Z} \quad\Rightarrow\quad Z = \frac{f B}{d}$$

Depth error grows with the square of distance: $\partial Z / \partial d = -Z^2 / (f B)$. That is why a wider baseline helps for far objects. After rectification, the epipolar lines are horizontal, so matching points only need a 1D search along the same row.

### Bird's-eye view (homography)

```bash
python -m src.extras.birdseye --image road.jpg --out results/birdseye.jpg
```

## Tests

```bash
python -m pytest tests -q
```
