"""Export and quantize multilingual-e5-small for the Vercel runtime."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from onnx import checker
from transformers import AutoModel, AutoTokenizer

from build_knowledge_base import (
    MAX_LENGTH,
    MODEL_ALLOW_PATTERNS,
    MODEL_NAME,
    VECTOR_SIZE,
)


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "runtime_models" / "multilingual-e5-small"


class E5OnnxModel(torch.nn.Module):
    def __init__(self, model: Any) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=False,
        )[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-export the model even when a valid deployment model already exists.",
    )
    args = parser.parse_args()

    float_model = MODEL_DIR / "model_fp32.onnx"
    quantized_model = MODEL_DIR / "model_int8.onnx"
    tokenizer_file = MODEL_DIR / "tokenizer.json"
    metadata_file = MODEL_DIR / "runtime_metadata.json"
    if not args.force and all(
        path.is_file()
        for path in (quantized_model, tokenizer_file, metadata_file)
    ):
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata.get("model") == MODEL_NAME and metadata.get("vector_size") == VECTOR_SIZE:
            checker.check_model(str(quantized_model))
            print(f"Existing Vercel model validated at {MODEL_DIR}")
            print(f"Quantized model size: {quantized_model.stat().st_size / (1024 * 1024):.1f} MiB")
            return

    model_path = snapshot_download(
        repo_id=MODEL_NAME,
        allow_patterns=MODEL_ALLOW_PATTERNS,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None or tokenizer.pad_token_id is None:
        raise ValueError(f"{MODEL_NAME} must define a padding token.")
    pad_token = tokenizer.pad_token
    pad_token_id = tokenizer.pad_token_id

    model = AutoModel.from_pretrained(
        model_path,
        use_safetensors=True,
        torch_dtype=torch.float32,
    ).cpu().eval()
    wrapper = E5OnnxModel(model).eval()
    sample = tokenizer(
        ["query: Vercel ONNX export check"],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (sample["input_ids"], sample["attention_mask"]),
        str(float_model),
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "last_hidden_state": {0: "batch", 1: "sequence"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    checker.check_model(str(float_model))
    shutil.copy2(Path(model_path) / "tokenizer.json", MODEL_DIR / "tokenizer.json")
    (MODEL_DIR / "runtime_metadata.json").write_text(
        json.dumps(
            {
                "model": MODEL_NAME,
                "vector_size": VECTOR_SIZE,
                "max_length": MAX_LENGTH,
                "pad_token": pad_token,
                "pad_token_id": pad_token_id,
                "pooling": "attention-mask mean pooling followed by L2 normalization",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    del wrapper, model, sample, tokenizer
    gc.collect()
    try:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "quantize_vercel_model.py"),
                str(float_model),
                str(quantized_model),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "externalize_vercel_model.py"),
                str(quantized_model),
            ],
            check=True,
        )
        checker.check_model(str(quantized_model))
    finally:
        float_model.unlink(missing_ok=True)
    print(f"Vercel model written to {MODEL_DIR}")
    print(f"Quantized model size: {quantized_model.stat().st_size / (1024 * 1024):.1f} MiB")


if __name__ == "__main__":
    main()
