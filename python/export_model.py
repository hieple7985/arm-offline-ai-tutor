#!/usr/bin/env python3

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.mobile_optimizer import optimize_for_mobile


BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = BASE_DIR / "models"


@dataclass
class ExportConfig:
    output_dir: Path
    seq_len: int = 64
    vocab_size: int = 32000
    hidden_size: int = 256


class TinyTutorModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_size, nhead=4)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (batch, seq_len)
        x = self.embed(input_ids)  # (batch, seq_len, hidden)
        x = x.transpose(0, 1)  # (seq_len, batch, hidden) for TransformerEncoder
        x = self.encoder(x)
        x = x.transpose(0, 1)  # (batch, seq_len, hidden)
        logits = self.lm_head(x)
        return logits


class ModelExporter:
    def __init__(self, config: ExportConfig) -> None:
        self.config = config
        self.output_dir = config.output_dir

    def build_model(self) -> nn.Module:
        model = TinyTutorModel(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size,
        )
        return model

    def export_torchscript(self, model: nn.Module) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        model.eval()
        dummy_input = torch.zeros(
            1, self.config.seq_len, dtype=torch.long
        )  # (batch, seq_len)
        traced = torch.jit.trace(model, dummy_input)
        traced.eval()

        full_path = self.output_dir / "tiny_tutor_torchscript.pt"
        traced.save(str(full_path))

        optimized = optimize_for_mobile(traced)
        lite_path = self.output_dir / "tiny_tutor_torchscript.ptl"
        optimized._save_for_lite_interpreter(str(lite_path))
        return lite_path

    def run(self) -> None:
        model = self.build_model()
        output_path = self.export_torchscript(model)
        print(f"Saved TorchScript model to {output_path}")


def parse_args() -> ExportConfig:
    parser = argparse.ArgumentParser(
        description="Export TinyTutor model for on-device inference."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory to save exported model files.",
    )
    parser.add_argument("--seq-len", type=int, default=64, help="Sequence length.")
    parser.add_argument("--vocab-size", type=int, default=32000, help="Vocab size.")
    parser.add_argument(
        "--hidden-size", type=int, default=256, help="Hidden size for the model."
    )
    args = parser.parse_args()
    return ExportConfig(
        output_dir=args.output_dir,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
    )


def main() -> None:
    config = parse_args()
    exporter = ModelExporter(config)
    exporter.run()


if __name__ == "__main__":
    main()
