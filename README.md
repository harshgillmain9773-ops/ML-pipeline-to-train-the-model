# Medicinal Plant Classification

This project fine-tunes an EfficientNetV2-S image classifier to identify medicinal
plant species. The training workflow is in `model3.ipynb`; it detects class names
from the dataset folders and writes a model checkpoint and `classes.json`.

## Requirements

- Python 3.9 or later
- PyTorch and Torchvision (install a build suitable for your CPU or CUDA setup)
- scikit-learn
- tqdm
- Pillow (used by the prediction notebook)
- Jupyter Notebook or JupyterLab

Install the Python packages in your environment:

```bash
pip install torch torchvision scikit-learn tqdm pillow jupyter
```

For GPU training, install the PyTorch build that matches your CUDA setup using
the instructions on the [PyTorch website](https://pytorch.org/get-started/locally/).
The notebook automatically selects CUDA when available and otherwise uses the
CPU.

## Dataset

The training notebook uses `torchvision.datasets.ImageFolder`. Arrange images
in one subfolder per plant class:

```text
dataset/
├── Tulsi/
│   ├── image_001.jpg
│   └── image_002.jpg
└── Hibiscus/
    ├── image_001.jpg
    └── image_002.jpg
```

Update `DATA_DIR` in `model3.ipynb` to the location of your dataset before
running it. The current notebook contains a machine-specific Windows path.
Class names are taken from the subfolder names and ordered by `ImageFolder`.
The included `classes.json` contains 28 class names.

## Train

1. Open `model3.ipynb` in Jupyter.
2. Set `DATA_DIR` to your dataset directory.
3. Run all cells.

The notebook uses a stratified 80/20 train/validation split, 256 × 256 input
images, and training-time random flips, rotations, and color jitter. It starts
from ImageNet-pretrained EfficientNetV2-S weights, freezes the first five
feature blocks, and trains the classifier for up to 25 epochs. The best
validation-accuracy checkpoint is saved as:

```text
medicinal_plant_modelnoleaf.pth
```

The class-name mapping is saved to `classes.json`. Both files are written to the
notebook's current working directory.

## Predict

`predict.ipynb` demonstrates top-3 image predictions. It currently loads
`medicinal_plant_model.pth` and resizes images to 384 × 384, so it is configured
for a different model variant than the checkpoint produced by `model3.ipynb`.
To use the `model3.ipynb` checkpoint, configure the prediction notebook to load
`medicinal_plant_modelnoleaf.pth` and use the same 256 × 256 preprocessing as
training. Keep `classes.json` alongside the notebook and checkpoint.

Predictions contain the predicted plant name and its confidence percentage.

## Training settings

| Setting | Value |
| --- | --- |
| Architecture | EfficientNetV2-S |
| Input size | 256 × 256 |
| Batch size | 16 |
| Maximum epochs | 25 |
| Learning rate | 0.0003 |
| Optimizer | AdamW |
| Validation split | 20% |

If training fails with a BatchNorm error indicating an input size of `[1, 512]`,
the final training batch contains only one image. Adjust the batch size so the
last batch has at least two images, or set `drop_last=True` on the training
DataLoader.
