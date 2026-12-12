"""Lightweight CRNN (CNN + BiLSTM + CTC) architecture for single-line MRZ recognition.

Input shape:  `(B, 1, 48, 576)` float32 normalized grayscale in `[-1, 1]`.
Output shape: `(B, T=144, C=38)` raw per-frame logits (`log_softmax` applied in CTC loss).

Why width downsampling is 4x (`576 -> 144`):
A 44-char TD3 line with long runs of repeated `<` fillers requires up to `44 + 43 = 87`
CTC frames (`<`, blank, `<`, blank, ...). `T=144` provides >3.2 frames/char while keeping
CPU BiLSTM latency under ~3 ms per MRZ.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from small_mrz.recognition.vocab import NUM_CLASSES


class _ConvBlock(nn.Module):
    """Conv2d + BatchNorm2d + ReLU building block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | tuple[int, int] = 3,
        padding: int | tuple[int, int] = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MRZCRNN(nn.Module):
    """Compact CNN + 2-layer BiLSTM sequence recognizer (~1.4M parameters)."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        rnn_hidden: int = 128,
        rnn_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        # Input: (B, 1, 48, 576)
        self.cnn = nn.Sequential(
            _ConvBlock(1, 32),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),     # -> (B, 32, 24, 288)
            _ConvBlock(32, 64),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),     # -> (B, 64, 12, 144)
            _ConvBlock(64, 128),
            _ConvBlock(128, 128),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),     # -> (B, 128, 6, 144)
            _ConvBlock(128, 256),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),     # -> (B, 256, 3, 144)
            # Collapse remaining 3-pixel height into 1D sequence without blurring width.
            _ConvBlock(256, 256, kernel_size=(3, 1), padding=(0, 0)),  # -> (B, 256, 1, 144)
        )
        self.feat_dropout = nn.Dropout(p=dropout)
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if rnn_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw frame logits `(B, T=144, num_classes)`."""
        feats = self.cnn(x)                 # (B, 256, 1, 144)
        seq = feats.squeeze(2).permute(0, 2, 1)  # (B, 144, 256)
        seq = self.feat_dropout(seq)
        rnn_out, _ = self.rnn(seq)          # (B, 144, 256)
        return self.classifier(rnn_out)     # (B, 144, 38)
