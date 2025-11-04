"""
captioner package
-----------------
A modular implementation of a CNN + Transformer based image captioning system.

Modules:
    models.py     - Contains EncoderCNN, DecoderTransformer, and Captioner classes.
    data.py       - Handles dataset loading, vocabulary building, and preprocessing.
    inference.py  - Provides caption generation utilities (e.g., beam search).
    utils.py      - Helper functions for metrics, plotting, etc.

This file exposes key classes and functions for easy import:
    from captioner import Captioner, generate, Vocab
"""

from .models import Captioner
from .inference import generate
from .data import Vocab

__all__ = ["Captioner", "generate", "Vocab"]
