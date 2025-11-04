import os
import random
import time
from typing import Dict, List, Tuple, Any

import torch
import numpy as np
import matplotlib.pyplot as plt
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score

# Ensure NLTK tokenizers
nltk.download("punkt", quiet=True)

# ---------------------------
# General Utilities
# ---------------------------

def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    """Create directory if it doesn’t exist."""
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def count_parameters(model: torch.nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Timer:
    """Context manager for measuring elapsed time."""
    def __init__(self, name: str = None):
        self.name = name
        self.start = None

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start
        if self.name:
            print(f"[⏱️ {self.name}] {elapsed:.2f}s elapsed.")
        else:
            print(f"[⏱️ Timer] {elapsed:.2f}s elapsed.")


# ---------------------------
# Metrics
# ---------------------------

def compute_bleu_scores(
    references: List[List[List[str]]],
    hypotheses: List[List[str]],
) -> Dict[str, float]:
    """
    Compute BLEU-1, BLEU-2, BLEU-3, BLEU-4.
    Args:
        references: [[[ref1_tokens], [ref2_tokens]], ...]
        hypotheses: [[hyp_tokens], ...]
    """
    smooth = SmoothingFunction().method4
    scores = {
        "bleu1": corpus_bleu(references, hypotheses, weights=(1.0, 0, 0, 0), smoothing_function=smooth),
        "bleu2": corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth),
        "bleu3": corpus_bleu(references, hypotheses, weights=(1/3, 1/3, 1/3, 0), smoothing_function=smooth),
        "bleu4": corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth),
    }
    return scores


def compute_meteor_scores(
    references: List[List[str]],
    hypotheses: List[str]
) -> float:
    """
    Compute average METEOR score across a corpus.
    Args:
        references: [["a man rides horse", "man on horse"], ...]
        hypotheses: ["a man riding a horse", ...]
    """
    total = 0.0
    count = 0
    for ref_list, hyp in zip(references, hypotheses):
        total += meteor_score(ref_list, hyp)
        count += 1
    return total / max(1, count)


# ---------------------------
# Visualization Helpers
# ---------------------------

def show_image_with_caption(
    image_tensor: torch.Tensor,
    caption: str,
    figsize: Tuple[int, int] = (6, 6),
    denormalize: bool = True,
) -> None:
    """
    Display a tensor image with generated caption.
    """
    img = image_tensor.clone().detach().cpu()
    if img.dim() == 4:
        img = img[0]
    if denormalize:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = img * std + mean
    img = img.permute(1, 2, 0).clamp(0, 1)

    plt.figure(figsize=figsize)
    plt.imshow(img)
    plt.axis("off")
    plt.title(caption, fontsize=12, wrap=True)
    plt.show()


# ---------------------------
# Logging
# ---------------------------

def log_metrics(epoch: int, loss: float, metrics: Dict[str, Any]) -> None:
    """Nicely print metrics and loss."""
    msg = f"Epoch {epoch:03d} | Loss: {loss:.4f}"
    if metrics:
        for k, v in metrics.items():
            msg += f" | {k.upper()}: {v:.4f}"
    print(msg)
