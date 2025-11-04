# captioner/models.py
import math
from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as models


# ---------------------------
# Encoder: CNN feature extractor
# ---------------------------
class EncoderCNN(nn.Module):
    """
    ResNet50 backbone -> (B, 2048, H/32, W/32)
    1x1 conv to d_model -> flatten to sequence: (S, B, d_model), where S = H'*W'
    """
    def __init__(self, d_model: int = 512, train_backbone: bool = False):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        # remove avgpool & fc
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])  # (B, 2048, H', W')
        for p in self.cnn.parameters():
            p.requires_grad = train_backbone

        self.proj = nn.Conv2d(2048, d_model, kernel_size=1)  # (B, d_model, H', W')

        self._init_parameters()

    def _init_parameters(self):
        nn.init.kaiming_normal_(self.proj.weight, mode="fan_out", nonlinearity="relu")
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W)
        Returns:
            memory: (S, B, d_model) sequence for Transformer decoder
        """
        feats = self.cnn(x)            # (B, 2048, H', W')
        feats = self.proj(feats)       # (B, d_model, H', W')
        B, D, H, W = feats.shape
        # Flatten spatial -> sequence length S = H'*W'
        feats = feats.flatten(2).permute(2, 0, 1).contiguous()  # (S, B, D)
        return feats


# ---------------------------
# Positional Encoding (sinusoidal)
# ---------------------------
class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # (max_len, 1, d_model) to broadcast across batch
        self.register_buffer("pe", pe.unsqueeze(1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (T, B, D)
        """
        T = x.size(0)
        return x + self.pe[:T]


# ---------------------------
# Transformer Decoder
# ---------------------------
class DecoderTransformer(nn.Module):
    """
    Standard Transformer decoder stack with tied output projection.
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_ff: int = 2048,
        dropout: float = 0.1,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = SinusoidalPE(d_model)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="relu",
            batch_first=False,  # (T,B,D)
            norm_first=False,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(d_model, vocab_size, bias=False)

        if tie_weights:
            self.out_proj.weight = self.tok_embed.weight  # weight tying

        self._init_parameters()

    def _init_parameters(self):
        nn.init.normal_(self.tok_embed.weight, mean=0.0, std=self.d_model ** -0.5)
        if not self.out_proj.weight is self.tok_embed.weight:
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=self.d_model ** -0.5)

    def forward(
        self,
        tgt_ids: torch.Tensor,                 # (T, B)
        memory: torch.Tensor,                  # (S, B, D) from Encoder
        tgt_mask: Optional[torch.Tensor],      # (T, T) causal mask (bool or float)
        tgt_key_padding_mask: Optional[torch.Tensor],  # (B, T) True for PAD positions
    ) -> torch.Tensor:
        """
        Returns:
            logits: (T, B, V)
        """
        tgt = self.tok_embed(tgt_ids)          # (T, B, D)
        tgt = self.pos_enc(tgt)                # (T, B, D)
        hs = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=None,
        )                                      # (T, B, D)
        logits = self.out_proj(hs)             # (T, B, V)
        return logits


# ---------------------------
# Top-level Captioner
# ---------------------------
class Captioner(nn.Module):
    """
    Wrapper around EncoderCNN + DecoderTransformer.

    Training call:
        logits = model(images, tgt_in, pad_id)
        loss = CE(logits.view(-1, V), tgt_out.view(-1))
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_ff: int = 2048,
        dropout: float = 0.1,
        tie_weights: bool = True,
        train_backbone: bool = False,
    ):
        super().__init__()
        self.encoder = EncoderCNN(d_model=d_model, train_backbone=train_backbone)
        self.decoder = DecoderTransformer(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_ff=dim_ff,
            dropout=dropout,
            tie_weights=tie_weights,
        )

    @staticmethod
    def _causal_mask(T: int, device: torch.device) -> torch.Tensor:
        """
        Upper-triangular (True masked) boolean mask of shape (T, T).
        """
        return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, images: torch.Tensor, tgt_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
        """
        Args:
            images: (B, 3, H, W)
            tgt_ids: (T, B) input tokens (<bos> .. last-1)
            pad_id: int, padding token id for key padding mask
        Returns:
            logits: (T, B, V)
        """
        device = images.device
        memory = self.encoder(images)  # (S, B, D)

        T = tgt_ids.size(0)
        tgt_mask = self._causal_mask(T, device)  # (T, T), bool

        # Key padding mask expects (B, T) with True where padding should be ignored
        tgt_key_padding_mask = (tgt_ids == pad_id).transpose(0, 1).contiguous()  # (B, T)

        logits = self.decoder(
            tgt_ids=tgt_ids,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return logits
