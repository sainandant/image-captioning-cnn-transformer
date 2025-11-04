import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from collections import Counter
import nltk
import re
import json

# Download tokenizer (if not already)
nltk.download('punkt', quiet=True)

# ---------------------------
# Vocabulary Class
# ---------------------------
class Vocab:
    def __init__(self, min_freq=5):
        self.min_freq = min_freq
        self.word2idx = {}
        self.idx2word = {}
        self.pad_token = "<pad>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.unk_token = "<unk>"

    def build(self, captions):
        counter = Counter()
        for cap in captions:
            tokens = nltk.word_tokenize(cap.lower())
            counter.update(tokens)

        words = [w for w, c in counter.items() if c >= self.min_freq]
        words = sorted(words)

        # Special tokens first
        self.word2idx = {
            self.pad_token: 0,
            self.bos_token: 1,
            self.eos_token: 2,
            self.unk_token: 3,
        }
        for i, w in enumerate(words, start=4):
            self.word2idx[w] = i

        self.idx2word = {i: w for w, i in self.word2idx.items()}

    def encode(self, caption):
        tokens = nltk.word_tokenize(caption.lower())
        ids = [self.word2idx.get(t, self.word2idx[self.unk_token]) for t in tokens]
        return [self.word2idx[self.bos_token]] + ids + [self.word2idx[self.eos_token]]

    def decode(self, ids):
        words = []
        for i in ids:
            word = self.idx2word.get(int(i), self.unk_token)
            if word in [self.pad_token, self.bos_token, self.eos_token]:
                continue
            words.append(word)
        return " ".join(words)

    def __len__(self):
        return len(self.word2idx)

    def pad_id(self): return self.word2idx[self.pad_token]
    def bos_id(self): return self.word2idx[self.bos_token]
    def eos_id(self): return self.word2idx[self.eos_token]

    # Save/load for checkpoint compatibility
    def state_dict(self):
        return {
            "word2idx": self.word2idx,
            "idx2word": self.idx2word,
            "min_freq": self.min_freq
        }

    @classmethod
    def from_state_dict(cls, state):
        vocab = cls(state["min_freq"])
        vocab.word2idx = state["word2idx"]
        vocab.idx2word = state["idx2word"]
        return vocab


# ---------------------------
# Image-Caption Dataset
# ---------------------------
class FlickrDataset(Dataset):
    """
    Expects a captions file with format:
        image_name.jpg|A man is riding a horse in a field.
    """
    def __init__(self, image_dir, captions_file, vocab, transform=None, split="train"):
        self.image_dir = image_dir
        self.vocab = vocab
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        self.samples = []
        with open(captions_file, "r", encoding="utf-8") as f:
            for line in f:
                if "|" not in line:
                    continue
                img, caption = line.strip().split("|", 1)
                img_path = os.path.join(image_dir, img)
                if os.path.exists(img_path):
                    self.samples.append((img_path, caption))

        if len(self.samples) == 0:
            raise ValueError("No valid image-caption pairs found. Check paths.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, caption = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        caption_ids = torch.tensor(self.vocab.encode(caption))
        return image, caption_ids


# ---------------------------
# Collate Function (batching)
# ---------------------------
def collate_fn(batch, pad_id):
    """
    Pads caption sequences to the same length per batch.
    Returns:
        images: Tensor (B, 3, 224, 224)
        tgt_in: Tensor (T, B)
        tgt_out: Tensor (T, B)
    """
    images, captions = zip(*batch)
    images = torch.stack(images, dim=0)

    lengths = [len(c) for c in captions]
    max_len = max(lengths)
    padded = torch.full((len(captions), max_len), pad_id, dtype=torch.long)

    for i, c in enumerate(captions):
        padded[i, :len(c)] = c

    # Teacher forcing: input vs. target offset by 1
    tgt_in = padded[:, :-1].T  # (T,B)
    tgt_out = padded[:, 1:].T  # (T,B)
    return images, tgt_in, tgt_out


# ---------------------------
# Utility to Build Vocab from Captions File
# ---------------------------
def build_vocab_from_file(captions_file, min_freq=5):
    captions = []
    with open(captions_file, "r", encoding="utf-8") as f:
        for line in f:
            if "|" in line:
                _, caption = line.strip().split("|", 1)
                captions.append(caption)
    vocab = Vocab(min_freq=min_freq)
    vocab.build(captions)
    return vocab
