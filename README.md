# Laboratory work 6: Working with open source code

Student: Anastasiia Yakobchuk, group FB-34
Course: Machine Learning Methods

## The paper

Chien-Yao Wang, Alexey Bochkovskiy, Hong-Yuan Mark Liao.
**YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors.**
CVPR 2023, [arXiv:2207.02696](https://arxiv.org/abs/2207.02696)

Original code: [WongKinYiu/yolov7](https://github.com/WongKinYiu/yolov7) (GPL-3.0)

## What is in this repository

`Anastasiia_Yakobchuk_FB-34_OSS.ipynb` is the whole work: a description of the paper, a
walkthrough of the code, the demo, and four measured ideas for improving the result.
All outputs are saved in the notebook, so it can be read without running it.

The notebook downloads the original repository and the weights itself, so nothing large is
stored here.

## How to run it

```bash
pip install -r requirements.txt
jupyter notebook Anastasiia_Yakobchuk_FB-34_OSS.ipynb
```

Everything runs on CPU. One full pass takes about 15 minutes, most of it in section 5.

## One fix that is needed

The original repository is from 2022 and does not start on a current PyTorch:

```
_pickle.UnpicklingError: Weights only load failed.
WeightsUnpickler error: Unsupported global: GLOBAL models.yolo.Model
```

In PyTorch 2.6 the default of `weights_only` in `torch.load` changed from `False` to `True`,
and YOLOv7 saves the whole model object rather than plain tensors. The notebook patches
`models/experimental.py` automatically.

## Results

Demo, 20 images, CPU:

| model | objects found | mean confidence | seconds per image |
|---|---|---|---|
| yolov7 (75 MB) | 136 | 0.80 | 0.63 |
| yolov7-tiny (13 MB) | 127 | 0.77 | 0.13 |

Four ideas for improvement, measured against YOLOv7 at 1280 with test time augmentation
used as a reference:

| idea | recall | objects found | seconds per image |
|---|---|---|---|
| 640, as it comes | 0.878 | 136 | 0.58 |
| 640 + TTA | 0.891 | 151 | 1.45 |
| 640 + tiling 2x2 | 0.959 | 230 | 2.98 |
| 1280 | 0.946 | 140 | 2.54 |

Preprocessing a dark image, recall against the detections on the original image:

| damage | nothing | CLAHE | gamma | gamma + CLAHE |
|---|---|---|---|---|
| mild, x0.35 | 0.912 | 0.890 | 0.912 | 0.868 |
| strong, x0.2 | 0.897 | 0.890 | 0.890 | 0.824 |
| severe, x0.1 | 0.588 | 0.632 | 0.632 | **0.699** |

Short version: raising the input size is the clean win, tiling finds the most small objects
but its precision was not verified, test time augmentation is not worth the time, and
preprocessing should only be switched on once the image is dark enough for the model to
start failing.
