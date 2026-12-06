"""Run a local CPU smoke test of the real TorchScript inference and JSON contracts."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

APP_SOURCE = Path(__file__).resolve().parents[1] / "lab2" / "modified" / "inference.py"
SPEC = importlib.util.spec_from_file_location("mednist_inference", APP_SOURCE)
inference = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(inference)


class TestScores(torch.nn.Module):
    def forward(self, image):
        # Exercise preprocessing: the final pixel determines the first class logit.
        first = 1 + image[:, 0, -1, -1] * 7
        zeros = torch.zeros((image.shape[0], 5), device=image.device)
        return torch.cat((first.unsqueeze(1), zeros), dim=1)


def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        sample = root / "input"
        model_dir = root / "models" / "mednist"
        sample.mkdir()
        model_dir.mkdir(parents=True)
        model = model_dir / "classifier.zip"
        torch.jit.trace(TestScores(), torch.zeros((1, 1, 64, 64))).save(str(model))
        pixels = np.zeros((64, 64), dtype=np.uint8)
        pixels[-1, -1] = 255
        image_path = sample / "synthetic.png"
        Image.fromarray(pixels).save(image_path)

        predictor = inference.MedNISTInference(root / "models")
        name, image = inference.load_image(sample)
        high = predictor.predict(name, image)
        low = predictor.predict(name, np.zeros_like(image))
        assert high["prediction"] == low["prediction"] == "AbdomenCT"
        assert high["confidence"] > 0.99 > low["confidence"]
        assert high["model_version"] == low["model_version"]
        assert high["inference_time_ms"] > 0
        assert inference.flag_for_review(high, high["confidence"])["review_required"] is False

        for label, result, expected in (("high", high, False), ("low", low, True)):
            reviewed = inference.flag_for_review(result, 0.90)
            path = inference.write_result(root / "output", reviewed)
            assert json.loads(path.read_text()) == reviewed
            assert reviewed["review_required"] is expected
            print(f"{label}: confidence={reviewed['confidence']:.6f}, review_required={expected}")

        Image.new("L", (32, 32)).save(image_path)
        try:
            inference.load_image(image_path)
        except ValueError as error:
            print(f"invalid size rejected: {error}")
        else:
            raise AssertionError("Expected invalid size to be rejected")

        (sample / "extra.jpeg").touch()
        try:
            inference.load_image(sample)
        except ValueError as error:
            print(f"ambiguous directory rejected: {error}")
        else:
            raise AssertionError("Expected multiple images to be rejected")

        print(f"Torch {torch.__version__}, device={predictor.device}: PASS with synthetic model")


if __name__ == "__main__":
    main()
