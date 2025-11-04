# captioner/evaluate.py
import os
import argparse
from collections import defaultdict
from typing import List, Tuple

import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

# Ensure tokenizer resources
nltk.download("punkt", quiet=True)

from captioner.models import Captioner
from captioner.data import Vocab
from captioner.inference import generate


def load_references(captions_file: str) -> Tuple[List[str], List[List[List[str]]]]:
    """
    Reads a captions file of lines: 'image.jpg|A caption here...'
    Returns:
        image_paths_unique: list of unique image filenames (not full path)
        references_tokenized: list (len = num_images) of lists of tokenized reference captions
                              e.g., [[["a","man","rides","a","horse"], ["man","on","horse"]], ...]
    """
    refs = defaultdict(list)
    with open(captions_file, "r", encoding="utf-8") as f:
        for line in f:
            if "|" not in line:
                continue
            img, caption = line.strip().split("|", 1)
            tokens = nltk.word_tokenize(caption.lower())
            refs[img].append(tokens)

    image_paths_unique = list(refs.keys())
    references_tokenized = [refs[img] for img in image_paths_unique]
    return image_paths_unique, references_tokenized


def build_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def load_image_tensor(full_path: str, tfm) -> torch.Tensor:
    img = Image.open(full_path).convert("RGB")
    return tfm(img).unsqueeze(0)  # (1,3,224,224)


def main():
    parser = argparse.ArgumentParser(description="Evaluate image captioning model (BLEU scores).")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing images.")
    parser.add_argument("--captions_file", type=str, required=True, help="File with 'image.jpg|caption' lines (val/test).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt) with 'model' and 'vocab'.")
    parser.add_argument("--beam_size", type=int, default=5)
    parser.add_argument("--max_len", type=int, default=30)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_samples_print", type=int, default=10, help="How many qualitative examples to print.")
    parser.add_argument("--save_csv", type=str, default="experiments/samples/predictions.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_csv), exist_ok=True)

    # Load checkpoint (model + vocab)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    vocab = Vocab.from_state_dict(ckpt["vocab"])

    model = Captioner(vocab_size=len(vocab))
    model.load_state_dict(ckpt["model"])
    model.to(args.device)
    model.eval()

    # Build refs and list of unique images
    image_names, references = load_references(args.captions_file)
    tfm = build_transform()

    # Hypotheses (tokenized) and raw strings for saving/printing
    hypotheses_tok: List[List[str]] = []
    hypotheses_raw: List[str] = []

    # Evaluate
    pbar = tqdm(image_names, desc="Evaluating")
    for img_name in pbar:
        full_path = os.path.join(args.image_dir, img_name)
        if not os.path.exists(full_path):
            # Skip missing images but keep alignment (also skip corresponding references later if needed)
            hypotheses_tok.append(["<missing>"])
            hypotheses_raw.append("<missing>")
            continue

        tensor = load_image_tensor(full_path, tfm).to(args.device)
        with torch.no_grad():
            caption_str = generate(model, tensor, vocab, beam_size=args.beam_size, max_len=args.max_len)

        # Tokenize hypothesis for BLEU
        hyp_tokens = nltk.word_tokenize(caption_str.lower())
        hypotheses_tok.append(hyp_tokens)
        hypotheses_raw.append(caption_str)

    # Filter any pairs where image was missing to keep lists aligned for BLEU
    filtered_refs = []
    filtered_hyps = []
    filtered_names = []
    for name, refs, hyp, hyp_raw in zip(image_names, references, hypotheses_tok, hypotheses_raw):
        if hyp == ["<missing>"]:
            continue
        filtered_refs.append(refs)
        filtered_hyps.append(hyp)
        filtered_names.append(name)

    # BLEU (corpus-level)
    smooth = SmoothingFunction().method4
    bleu1 = corpus_bleu(filtered_refs, filtered_hyps, weights=(1.0, 0, 0, 0), smoothing_function=smooth)
    bleu2 = corpus_bleu(filtered_refs, filtered_hyps, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    bleu3 = corpus_bleu(filtered_refs, filtered_hyps, weights=(0.33, 0.33, 0.34, 0), smoothing_function=smooth)
    bleu4 = corpus_bleu(filtered_refs, filtered_hyps, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    print("\n=== BLEU Scores (corpus) ===")
    print(f"BLEU-1: {bleu1:.4f}")
    print(f"BLEU-2: {bleu2:.4f}")
    print(f"BLEU-3: {bleu3:.4f}")
    print(f"BLEU-4: {bleu4:.4f}")

    # Qualitative examples
    print("\n=== Sample Predictions ===")
    for i in range(min(args.num_samples_print, len(filtered_names))):
        name = filtered_names[i]
        hyp_str = " ".join(filtered_hyps[i])
        refs_readable = [" ".join(r) for r in filtered_refs[i]]
        print(f"[{i+1}] {name}")
        print(f"   Hyp: {hyp_str}")
        for ri, ref in enumerate(refs_readable[:3], start=1):
            print(f"   Ref{ri}: {ref}")
        print()

    # Save CSV
    try:
        import csv
        with open(args.save_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "prediction"])
            for name, hyp in zip(filtered_names, hypotheses_raw[:len(filtered_names)]):
                writer.writerow([name, hyp])
        print(f"\nSaved predictions to: {args.save_csv}")
    except Exception as e:
        print(f"Could not save CSV due to error: {e}")


if __name__ == "__main__":
    main()
