# captioner/train.py
import os
import math
import argparse
import random
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import yaml
    HAVE_YAML = True
except Exception:
    HAVE_YAML = False

import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

# Ensure tokenizer resources
nltk.download("punkt", quiet=True)

from captioner.models import Captioner
from captioner.data import (
    FlickrDataset,
    build_vocab_from_file,
    collate_fn,
    Vocab,
)
from captioner.inference import generate


# ---------------------------
# Utilities
# ---------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_device(user_pref: Optional[str] = None) -> str:
    if user_pref is not None:
        return user_pref
    return "cuda" if torch.cuda.is_available() else "cpu"


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def save_checkpoint(path: str, model: nn.Module, vocab: Vocab, extra: Optional[Dict[str, Any]] = None) -> None:
    payload = {
        "model": model.state_dict(),
        "vocab": vocab.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_references(captions_file: str) -> Tuple[List[str], List[List[List[str]]]]:
    """
    Parse a 'image.jpg|caption' file into tokenized references grouped per image.
    Returns:
        image_names (list[str]), references (list[list[list[str]]])
    """
    from collections import defaultdict
    refs = defaultdict(list)
    with open(captions_file, "r", encoding="utf-8") as f:
        for line in f:
            if "|" not in line:
                continue
            img, caption = line.strip().split("|", 1)
            toks = nltk.word_tokenize(caption.lower())
            refs[img].append(toks)
    image_names = list(refs.keys())
    grouped = [refs[n] for n in image_names]
    return image_names, grouped


# ---------------------------
# Config structure
# ---------------------------
@dataclass
class TrainConfig:
    # data
    image_dir: str = "data/Flickr8k/Images"
    train_captions: str = "data/flickr8k_train.txt"
    val_captions: Optional[str] = None
    min_freq: int = 5

    # model
    d_model: int = 512
    nhead: int = 8
    num_layers: int = 4
    dim_ff: int = 2048
    dropout: float = 0.1
    tie_weights: bool = True
    train_backbone: bool = False

    # train
    epochs: int = 15
    batch_size: int = 32
    lr: float = 2.5e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42
    num_workers: int = 4
    device: Optional[str] = None
    amp: bool = True

    # decoding for val
    beam_size: int = 5
    max_len: int = 30
    length_alpha: float = 0.7

    # paths
    out_dir: str = "experiments/runs"
    save_every: int = 1  # epochs
    resume: Optional[str] = None  # path to checkpoint

    # logging
    print_every: int = 50


def load_config(args: argparse.Namespace) -> TrainConfig:
    cfg = TrainConfig()
    if args.config:
        if not HAVE_YAML:
            raise RuntimeError("pyyaml not installed but --config was provided.")
        with open(args.config, "r", encoding="utf-8") as f:
            y = yaml.safe_load(f)
        for k, v in (y or {}).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

    # CLI overrides (if provided)
    for field in vars(cfg).keys():
        if getattr(args, field, None) is not None:
            setattr(cfg, field, getattr(args, field))
    return cfg


# ---------------------------
# Training / Validation
# ---------------------------
def build_loaders(cfg: TrainConfig, vocab: Vocab):
    train_ds = FlickrDataset(
        image_dir=cfg.image_dir,
        captions_file=cfg.train_captions,
        vocab=vocab,
        split="train",
    )
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=lambda b: collate_fn(b, vocab.word2idx["<pad>"]),
    )

    val_dl = None
    if cfg.val_captions:
        # Build a dataset but we only need images & a single ref, evaluation will load all refs
        val_ds = FlickrDataset(
            image_dir=cfg.image_dir,
            captions_file=cfg.val_captions,
            vocab=vocab,
            split="val",
        )
        # For val, we'll just iterate unique images; duplicates okay (we'll dedupe by name list during BLEU)
        val_dl = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
            collate_fn=lambda b: collate_fn(b, vocab.word2idx["<pad>"]),
        )
    return train_dl, val_dl


def validate_bleu(
    model: Captioner,
    cfg: TrainConfig,
    vocab: Vocab,
) -> Dict[str, float]:
    """
    Compute corpus BLEU-1..4 on the validation file if provided.
    """
    from torchvision import transforms
    from PIL import Image

    if not cfg.val_captions:
        return {}

    # refs grouped by image:
    image_names, references = load_references(cfg.val_captions)

    # prep transform to align with training
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    device = next(model.parameters()).device
    model.eval()

    hyps: List[List[str]] = []
    valid_refs: List[List[List[str]]] = []

    # We iterate over unique image names to avoid duplicate scoring
    for name, refs in tqdm(list(zip(image_names, references)), desc="Validating (BLEU)"):
        img_path = os.path.join(cfg.image_dir, name)
        if not os.path.exists(img_path):
            # skip if image missing
            continue
        with Image.open(img_path).convert("RGB") as im:
            x = tfm(im).unsqueeze(0).to(device)
        with torch.no_grad():
            cap = generate(
                model, x, vocab,
                method="beam",
                beam_size=cfg.beam_size,
                max_len=cfg.max_len,
                length_alpha=cfg.length_alpha,
            )
        hyp_tok = nltk.word_tokenize(cap.lower())
        hyps.append(hyp_tok)
        valid_refs.append(refs)

    smooth = SmoothingFunction().method4
    b1 = corpus_bleu(valid_refs, hyps, weights=(1.0, 0, 0, 0), smoothing_function=smooth)
    b2 = corpus_bleu(valid_refs, hyps, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    b3 = corpus_bleu(valid_refs, hyps, weights=(0.33, 0.33, 0.34, 0), smoothing_function=smooth)
    b4 = corpus_bleu(valid_refs, hyps, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    return {"bleu1": b1, "bleu2": b2, "bleu3": b3, "bleu4": b4}


def train(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = torch.device(default_device(cfg.device))
    ensure_dir(cfg.out_dir)

    # Build vocab from training captions
    vocab = build_vocab_from_file(cfg.train_captions, min_freq=cfg.min_freq)

    # Data
    train_dl, _ = build_loaders(cfg, vocab)

    # Model & optim
    model = Captioner(
        vocab_size=len(vocab),
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_ff=cfg.dim_ff,
        dropout=cfg.dropout,
        tie_weights=cfg.tie_weights,
        train_backbone=cfg.train_backbone,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.word2idx["<pad>"],
        label_smoothing=cfg.label_smoothing,
    )
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Cosine with warmup (simple linear warmup steps = one epoch worth of steps / 10)
    total_steps = len(train_dl) * cfg.epochs
    warmup_steps = max(1, len(train_dl) // 10)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # AMP
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and device.type == "cuda"))

    # Optionally resume
    global_step = 0
    best_metric = -1.0  # track best BLEU-4 (if val provided) else lowest loss negated
    if cfg.resume and os.path.exists(cfg.resume):
        ckpt = torch.load(cfg.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            global_step = ckpt.get("global_step", 0)
            best_metric = ckpt.get("best_metric", best_metric)
        except Exception:
            pass
        print(f"Resumed from {cfg.resume}")

    # Train loop
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0

        pbar = tqdm(enumerate(train_dl, start=1), total=len(train_dl), desc=f"Epoch {epoch}/{cfg.epochs}")
        for step, (images, tgt_in, tgt_out) in pbar:
            images = images.to(device, non_blocking=True)
            tgt_in = tgt_in.to(device, non_blocking=True)
            tgt_out = tgt_out.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg.amp and device.type == "cuda")):
                logits = model(images, tgt_in, pad_id=vocab.word2idx["<pad>"])  # (T,B,V)
                loss = criterion(logits.flatten(0, 1), tgt_out.flatten())

            scaler.scale(loss).backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            global_step += 1

            if step % cfg.print_every == 0 or step == len(train_dl):
                lr = scheduler.get_last_lr()[0]
                pbar.set_postfix(loss=f"{running_loss/step:.4f}", lr=f"{lr:.2e}")

        avg_train_loss = running_loss / max(1, len(train_dl))
        print(f"\nEpoch {epoch} - Train Loss: {avg_train_loss:.4f}")

        # Validation (optional)
        metrics = {}
        if cfg.val_captions:
            metrics = validate_bleu(model, cfg, vocab)
            msg = " | ".join([f"{k.upper()}={v:.4f}" for k, v in metrics.items()])
            print(f"Validation: {msg}")

        # Determine "score" for best model
        if metrics and "bleu4" in metrics:
            score = metrics["bleu4"]
            is_better = score > best_metric
        else:
            # If no val, pick lowest train loss
            score = -avg_train_loss
            is_better = score > best_metric

        # Save checkpoints
        if epoch % max(1, cfg.save_every) == 0:
            ckpt_path = os.path.join(cfg.out_dir, f"epoch{epoch}.pt")
            save_checkpoint(
                ckpt_path, model, vocab,
                extra={
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "global_step": global_step,
                    "best_metric": best_metric,
                }
            )
            print(f"Saved checkpoint: {ckpt_path}")

        if is_better:
            best_metric = score
            best_path = os.path.join(cfg.out_dir, "best.pt")
            save_checkpoint(
                best_path, model, vocab,
                extra={
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "global_step": global_step,
                    "best_metric": best_metric,
                }
            )
            print(f"✅ New best model saved to: {best_path} (score={best_metric:.4f})")


# ---------------------------
# CLI
# ---------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CNN+Transformer Image Captioner")
    p.add_argument("--config", type=str, default=None, help="Path to a YAML config.")
    # Allow overriding common fields from CLI (all optional)
    p.add_argument("--image_dir", type=str)
    p.add_argument("--train_captions", type=str)
    p.add_argument("--val_captions", type=str)
    p.add_argument("--min_freq", type=int)
    p.add_argument("--d_model", type=int)
    p.add_argument("--nhead", type=int)
    p.add_argument("--num_layers", type=int)
    p.add_argument("--dim_ff", type=int)
    p.add_argument("--dropout", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight_decay", type=float)
    p.add_argument("--label_smoothing", type=float)
    p.add_argument("--grad_clip", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--num_workers", type=int)
    p.add_argument("--device", type=str, help="'cuda' or 'cpu'")
    p.add_argument("--amp", type=lambda x: str(x).lower() in {"1","true","yes"})
    p.add_argument("--beam_size", type=int)
    p.add_argument("--max_len", type=int)
    p.add_argument("--length_alpha", type=float)
    p.add_argument("--out_dir", type=str)
    p.add_argument("--save_every", type=int)
    p.add_argument("--resume", type=str)
    p.add_argument("--print_every", type=int)
    p.add_argument("--train_backbone", type=lambda x: str(x).lower() in {"1","true","yes"})
    p.add_argument("--tie_weights", type=lambda x: str(x).lower() in {"1","true","yes"})
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args)
    train(cfg)
