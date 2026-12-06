"""Input and TorchScript contracts for the MONAI MedNIST sample."""

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from PIL import Image

CLASSES = ("AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT")
IMAGE_SIZE = (64, 64)
DEFAULT_THRESHOLD = 0.90


def load_image(path: Path) -> tuple[str, np.ndarray]:
    if path.is_dir():
        images = sorted(
            file for file in path.iterdir()
            if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if len(images) != 1:
            raise ValueError(f"Expected one JPEG or PNG in {path}, found {len(images)}")
        path = images[0]
    with Image.open(path) as image:
        if image.format not in {"JPEG", "PNG"} or image.size != IMAGE_SIZE:
            raise ValueError(f"Expected a 64×64 JPEG or PNG, got {image.format} {image.size}: {path}")
        return path.name, np.array(image.convert("L"), dtype=np.uint8)


def resolve_model(path: Path) -> Path:
    if path.is_dir():
        models = sorted(file for file in path.rglob("classifier.zip") if file.is_file())
        if len(models) != 1:
            raise ValueError(f"Expected one classifier.zip under {path}, found {len(models)}")
        return models[0]
    if not path.is_file():
        raise FileNotFoundError(f"TorchScript model was not found: {path}")
    return path


class MedNISTInference:
    def __init__(self, path: Path):
        model_path = resolve_model(path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        digest = hashlib.sha256()
        with model_path.open("rb") as model_file:
            for block in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(block)
            model_file.seek(0)
            self.model = torch.jit.load(model_file, map_location=self.device).eval()
        self.version = f"sha256:{digest.hexdigest()}"

    def predict(self, image_name: str, image: np.ndarray) -> dict:
        # Matches ScaleIntensity's per-image min/max normalization for uint8 grayscale.
        minimum, maximum = int(image.min()), int(image.max())
        normalized = image.astype(np.float32) - minimum
        if maximum > minimum:
            normalized /= maximum - minimum
        tensor = torch.from_numpy(normalized)[None, None].to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = perf_counter()
        with torch.inference_mode():
            logits = self.model(tensor)
            if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, len(CLASSES)):
                raise ValueError("MedNIST model must return a [1, 6] logits tensor")
            score, index = logits.float().softmax(dim=1).max(dim=1)
            confidence, class_index = score.item(), index.item()
        elapsed_ms = (perf_counter() - started) * 1000
        if not math.isfinite(confidence):
            raise ValueError("MedNIST model returned non-finite probabilities")
        return {
            "image": image_name,
            "prediction": CLASSES[class_index],
            "confidence": confidence,
            "model_version": self.version,
            "inference_time_ms": elapsed_ms,
        }


def flag_for_review(result: dict, threshold: float) -> dict:
    if not 0 <= threshold <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1")
    return {**result, "review_required": result["confidence"] < threshold}


def write_result(directory: Path, result: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "output.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as temporary:
        temp_path = Path(temporary.name)
        try:
            json.dump(result, temporary, indent=2, ensure_ascii=False, allow_nan=False)
            temporary.write("\n")
            temporary.close()
            os.replace(temp_path, output)
        finally:
            temp_path.unlink(missing_ok=True)
    return output


def main():
    """Run the inference components directly for CPU/GPU diagnostics."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    name, image = load_image(args.image)
    engine = MedNISTInference(args.model)
    result = flag_for_review(engine.predict(name, image), args.threshold)
    path = write_result(args.output, result)
    print(f"Torch {torch.__version__}; device={engine.device}; image={image.shape} {image.dtype}")
    print(path.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
