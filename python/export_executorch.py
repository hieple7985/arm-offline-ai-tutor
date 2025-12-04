#!/usr/bin/env python3

import argparse
from pathlib import Path

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
    XnnpackPartitioner,
)
from executorch.exir import to_edge_transform_and_lower
from torch.export import export

from export_model import TinyTutorModel, ExportConfig


class ExecuTorchExporter:
    def __init__(self, config: ExportConfig) -> None:
        self.config = config
        self.output_dir = config.output_dir

    def build_model(self) -> TinyTutorModel:
        model = TinyTutorModel(
            vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size,
        )
        model.eval()
        return model

    def export_pte(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        model = self.build_model()
        example_inputs = (
            torch.zeros(1, self.config.seq_len, dtype=torch.long),
        )
        exported_program = export(model, example_inputs)
        executorch_program = to_edge_transform_and_lower(
            exported_program,
            partitioner=[XnnpackPartitioner()],
        ).to_executorch()
        output_path = self.output_dir / "tiny_tutor_xnnpack.pte"
        with output_path.open("wb") as f:
            f.write(executorch_program.buffer)
        return output_path

    def run(self) -> None:
        output_path = self.export_pte()
        print(f"Saved ExecuTorch program to {output_path}")


def parse_args() -> ExportConfig:
    default_output_dir = Path(__file__).resolve().parents[1] / "models"
    parser = argparse.ArgumentParser(
        description="Export TinyTutor model to ExecuTorch .pte format."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir,
        help="Directory to save exported ExecuTorch program.",
    )
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--hidden-size", type=int, default=256)
    args = parser.parse_args()
    return ExportConfig(
        output_dir=args.output_dir,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
    )


def main() -> None:
    config = parse_args()
    exporter = ExecuTorchExporter(config)
    exporter.run()


if __name__ == "__main__":
    main()
