"""Split ONNX model weights so no deployment file exceeds 100 MB."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import onnx


MAX_FILE_BYTES = 100_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    model_path = parser.parse_args().model_path.resolve()
    staging_dir = model_path.parent / ".externalized"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir()
    staged_model = staging_dir / model_path.name

    model = onnx.load_model(str(model_path), load_external_data=True)
    onnx.save_model(
        model,
        str(staged_model),
        save_as_external_data=True,
        all_tensors_to_one_file=False,
        size_threshold=1_000_000,
    )
    onnx.checker.check_model(str(staged_model))

    external_files = [
        path for path in staging_dir.iterdir() if path != staged_model
    ]
    for path in external_files:
        if path.stat().st_size >= MAX_FILE_BYTES:
            raise ValueError(
                f"ONNX weight shard {path.name} is too large for a regular GitHub file."
            )
        os.replace(path, model_path.parent / path.name)
    os.replace(staged_model, model_path)
    shutil.rmtree(staging_dir)


if __name__ == "__main__":
    main()
