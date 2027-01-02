"""
Torch device choice for NER training and inference.
"""

from typing import Literal

import torch

TorchDevice = Literal["mps", "cuda", "cpu"]


def select_torch_device() -> TorchDevice:
    """Prefer Apple MPS, then CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
