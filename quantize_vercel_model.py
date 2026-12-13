"""Quantize an exported ONNX E5 model in a memory-isolated process."""

from __future__ import annotations

import argparse

from onnxruntime.quantization import QuantType, quantize_dynamic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()
    quantize_dynamic(
        model_input=args.source,
        model_output=args.destination,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )


if __name__ == "__main__":
    main()
