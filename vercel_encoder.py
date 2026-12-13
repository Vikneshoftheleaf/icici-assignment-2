"""ONNX Runtime query encoder for the Vercel deployment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

from build_knowledge_base import MAX_LENGTH, MODEL_NAME, VECTOR_SIZE


class OnnxE5Encoder:
    def __init__(self, model_dir: Path) -> None:
        model_path = model_dir / "model_int8.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        metadata_path = model_dir / "runtime_metadata.json"
        if not model_path.is_file() or not tokenizer_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"Vercel E5 model files are missing from {model_dir}. "
                "Run `python export_vercel_model.py` before deploying."
            )

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("model") != MODEL_NAME or metadata.get("vector_size") != VECTOR_SIZE:
            raise ValueError(f"ONNX model metadata in {metadata_path} does not match the Qdrant index.")
        if metadata.get("max_length") != MAX_LENGTH:
            raise ValueError(f"ONNX model max length in {metadata_path} does not match the E5 configuration.")

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {item.name for item in self._session.get_inputs()}
        self._tokenizer_path = tokenizer_path
        self._pad_token = str(metadata["pad_token"])
        self._pad_token_id = int(metadata["pad_token_id"])
        self._max_length = int(metadata["max_length"])

    def encode(
        self,
        texts: list[str],
        input_type: str,
        batch_size: int,
    ) -> list[list[float]]:
        if input_type not in {"query", "passage"}:
            raise ValueError(f"Unsupported E5 input type: {input_type}")
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        if not texts:
            return []

        tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
        tokenizer.enable_truncation(max_length=self._max_length)
        actual_pad_id = tokenizer.token_to_id(self._pad_token)
        if actual_pad_id != self._pad_token_id:
            raise ValueError("The ONNX model pad token does not match tokenizer.json.")
        tokenizer.enable_padding(
            direction="right",
            pad_id=self._pad_token_id,
            pad_type_id=0,
            pad_token=self._pad_token,
        )

        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = [f"{input_type}: {text}" for text in texts[start : start + batch_size]]
            encodings = tokenizer.encode_batch(batch)
            input_values: dict[str, np.ndarray[Any, Any]] = {
                "input_ids": np.asarray(
                    [encoding.ids for encoding in encodings],
                    dtype=np.int64,
                ),
                "attention_mask": np.asarray(
                    [encoding.attention_mask for encoding in encodings],
                    dtype=np.int64,
                ),
                "token_type_ids": np.asarray(
                    [encoding.type_ids for encoding in encodings],
                    dtype=np.int64,
                ),
            }
            unsupported_inputs = self._input_names - input_values.keys()
            if unsupported_inputs:
                raise RuntimeError(
                    f"ONNX model has unsupported inputs: {sorted(unsupported_inputs)}"
                )
            model_inputs = {
                name: input_values[name]
                for name in self._input_names
            }
            hidden = self._session.run(None, model_inputs)[0]
            mask = input_values["attention_mask"][:, :, None].astype(hidden.dtype)
            pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
            norms = np.linalg.norm(pooled, ord=2, axis=1, keepdims=True)
            embeddings = pooled / np.maximum(norms, 1e-12)
            vectors.extend(embeddings.astype(np.float32).tolist())

        if any(len(vector) != VECTOR_SIZE for vector in vectors):
            raise RuntimeError(f"E5 vectors must have {VECTOR_SIZE} dimensions.")
        return vectors
