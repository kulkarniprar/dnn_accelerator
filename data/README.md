# CIFAR-10 Dataset

CIFAR-10 images are downloaded automatically by `torchvision` on first run.

Default download path: `./data/cifar10` (configured in `configs/baseline.yaml`).

Do NOT commit image data to source control. This directory is in `.gitignore`.

## Structure after download

```
data/cifar10/
└── cifar-10-batches-py/   ← raw CIFAR-10 Python format
```

## Manual download

If automatic download fails:
1. Download from: https://www.cs.toronto.edu/~kriz/cifar.html
2. Extract `cifar-10-python.tar.gz` into `data/cifar10/`
