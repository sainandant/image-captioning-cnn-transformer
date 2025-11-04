# captioner/inference.py
import math
from typing import List, Tuple, Optional

import torch
from torch import Tensor
from torchvision import transforms
from PIL import Image

from .models import Captioner


# ---------------------------
# Image preprocessing
# ---------------------------
_preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

def preprocess_image(img: Image.Image) -> Tensor:
    """
    Convert a PIL image to a normalized tensor of shape (1, 3, 224, 224).
    """
    return _preprocess(img).unsqueeze(0)


# ---------------------------
# Masks
# ---------------------------
def causal_mask(T: int, device: Optional[torch.device] = None) -> Tensor:
    """
    Upper-triangular mask with True above diagonal (masked positions).
    Shape: (T, T), dtype=bool
    """
    m = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
    return m


# ---------------------------
# Decoding utilities
# ---------------------------
def _length_normalize(log_prob_sum: float, length: int, alpha: float) -> float:
    """
    Apply length normalization from GNMT / Google NMT:
        score = log_prob_sum / ((5 + length) ** alpha / (5 + 1) ** alpha)
    """
    if alpha <= 0.0:
        return log_prob_sum
    denom = ((5.0 + length) ** alpha) / ((5.0 + 1.0) ** alpha)
    return log_prob_sum / denom


@torch.no_grad()
def greedy_decode(
    model: Captioner,
    image_tensor: Tensor,
    vocab,
    max_len: int = 30,
    temperature: float = 1.0,
) -> str:
    """
    Greedy decoding: picks argmax token at each step.
    """
    device = next(model.parameters()).device
    model.eval()

    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)  # (1, 3, H, W)
    image_tensor = image_tensor.to(device)

    memory = model.encoder(image_tensor)  # (S, 1, D)

    tokens = [vocab.bos_id()]
    for _ in range(max_len):
        tgt = torch.tensor(tokens, device=device, dtype=torch.long).unsqueeze(1)  # (T, 1)
        T = tgt.size(0)
        mask = causal_mask(T, device)

        logits = model.decoder(tgt, memory, tgt_mask=mask, tgt_key_padding_mask=None)  # (T, 1, V)
        next_logits = logits[-1, 0, :]  # (V,)

        if temperature and temperature != 1.0:
            next_logits = next_logits / temperature

        next_id = int(torch.argmax(next_logits).item())
        tokens.append(next_id)
        if next_id == vocab.eos_id():
            break

    return vocab.decode(tokens)


@torch.no_grad()
def beam_search_decode(
    model: Captioner,
    image_tensor: Tensor,
    vocab,
    beam_size: int = 5,
    max_len: int = 30,
    length_alpha: float = 0.7,
    temperature: float = 1.0,
    repetition_penalty: float = 1.0,
) -> str:
    """
    Standard beam search with length normalization.
    Each beam keeps (tokens, cumulative_log_prob).
    """
    device = next(model.parameters()).device
    model.eval()

    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)  # (1, 3, H, W)
    image_tensor = image_tensor.to(device)

    memory = model.encoder(image_tensor)  # (S, 1, D)

    BOS, EOS = vocab.bos_id(), vocab.eos_id()
    beams: List[Tuple[List[int], float]] = [([BOS], 0.0)]
    completed: List[Tuple[List[int], float]] = []

    for _ in range(max_len):
        new_beams: List[Tuple[List[int], float]] = []

        for tokens, score in beams:
            if tokens[-1] == EOS:
                # Already finished: carry forward unchanged
                completed.append((tokens, score))
                new_beams.append((tokens, score))
                continue

            tgt = torch.tensor(tokens, device=device, dtype=torch.long).unsqueeze(1)  # (T,1)
            T = tgt.size(0)
            mask = causal_mask(T, device)

            logits = model.decoder(tgt, memory, tgt_mask=mask, tgt_key_padding_mask=None)  # (T,1,V)
            next_logits = logits[-1, 0, :]  # (V,)

            # Optional temperature
            if temperature and temperature != 1.0:
                next_logits = next_logits / temperature

            # Optional repetition penalty (simple version)
            if repetition_penalty != 1.0:
                next_logits = _apply_repetition_penalty(next_logits, tokens, repetition_penalty)

            log_probs = torch.log_softmax(next_logits, dim=-1)  # (V,)
            topk = torch.topk(log_probs, k=beam_size)
            next_ids = topk.indices.tolist()
            next_scores = topk.values.tolist()

            for nid, lp in zip(next_ids, next_scores):
                new_tokens = tokens + [int(nid)]
                new_score = score + float(lp)
                new_beams.append((new_tokens, new_score))

        # Select top beams by length-normalized score
        # Compute normalized score only for ranking; keep raw for accumulation
        ranked = sorted(
            new_beams,
            key=lambda b: _length_normalize(b[1], len(b[0]), length_alpha),
            reverse=True
        )[:beam_size]

        beams = ranked

        # Early stopping if all beams ended with EOS
        if all(b[0][-1] == EOS for b in beams):
            completed.extend(beams)
            break

    # Choose best completed beam; fall back to best current
    pool = completed if completed else beams
    best = max(pool, key=lambda b: _length_normalize(b[1], len(b[0]), length_alpha))[0]
    return vocab.decode(best)


def _apply_repetition_penalty(logits: Tensor, tokens: List[int], penalty: float) -> Tensor:
    """
    Simple repetition penalty: reduce scores for already used tokens.
    """
    if penalty <= 1.0 or len(tokens) == 0:
        return logits
    logits = logits.clone()
    unique = set(tokens)
    logits[list(unique)] /= penalty
    return logits


# ---------------------------
# Public entry point
# ---------------------------
@torch.no_grad()
def generate(
    model: Captioner,
    image_tensor: Tensor,
    vocab,
    method: str = "beam",
    beam_size: int = 5,
    max_len: int = 30,
    length_alpha: float = 0.7,
    temperature: float = 1.0,
    repetition_penalty: float = 1.0,
) -> str:
    """
    Convenience wrapper used by the Streamlit app.

    Args:
        method: "beam" or "greedy"
        beam_size: beams for beam search
        max_len: maximum generated tokens (including <eos>)
        length_alpha: length norm strength for beam search (0 = off)
        temperature: softmax temperature (1.0 = off)
        repetition_penalty: >1.0 to penalize repeated tokens

    Returns:
        Detokenized caption string (without special tokens).
    """
    if method.lower() == "greedy":
        return greedy_decode(
            model, image_tensor, vocab,
            max_len=max_len, temperature=temperature
        )
    else:
        return beam_search_decode(
            model, image_tensor, vocab,
            beam_size=beam_size, max_len=max_len,
            length_alpha=length_alpha, temperature=temperature,
            repetition_penalty=repetition_penalty
        )
