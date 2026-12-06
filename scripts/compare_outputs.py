"""Compare local and MAP outputs using the application contracts."""

import argparse
import json
import math
import re
from pathlib import Path

CLASSES = {"AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"}
FIELDS = {"image", "prediction", "confidence", "model_version", "inference_time_ms", "review_required"}


def checked_result(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(result, dict)
        or set(result) != FIELDS
        or not isinstance(result["image"], str)
        or not result["image"]
        or result["prediction"] not in CLASSES
        or not isinstance(result["model_version"], str)
        or not re.fullmatch(r"sha256:[a-f0-9]{64}", result["model_version"])
        or type(result["confidence"]) not in (float, int)
        or not 0 <= result["confidence"] <= 1
        or type(result["inference_time_ms"]) not in (float, int)
        or not math.isfinite(result["inference_time_ms"])
        or result["inference_time_ms"] < 0
        or type(result["review_required"]) is not bool
    ):
        raise ValueError(f"Invalid MedNIST result: {path}")
    return result


def compare_images(first, second):
    import numpy as np
    from PIL import Image

    with Image.open(first) as image:
        before = np.asarray(image, dtype=np.int16)
    with Image.open(second) as image:
        after = np.asarray(image, dtype=np.int16)
    if before.shape != after.shape or before.ndim != 3:
        raise ValueError(f"Unexpected or unequal image shapes: {before.shape}, {after.shape}")
    delta = np.abs(before - after)
    return {
        "width": before.shape[1],
        "height": before.shape[0],
        "channels": before.shape[2],
        "differing_pixels": int(np.count_nonzero(np.any(delta, axis=2))),
        "mean_absolute_channel_difference": float(delta.mean()),
        "max_absolute_channel_difference": int(delta.max()),
        "equal": not bool(delta.any()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("images", "json", "baseline-json"))
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--equal", action="store_true", help="Require identical image pixels")
    args = parser.parse_args()
    if args.mode == "images":
        result = compare_images(args.first, args.second)
        passed = result["equal"] if args.equal else not result["equal"]
    elif args.mode == "baseline-json":
        reference = json.loads(args.first.read_text(encoding="utf-8"))
        prediction = checked_result(args.second)["prediction"]
        passed = reference == prediction
        result = {"baseline": reference, "modified": prediction, "equal": passed}
    else:
        local, container = checked_result(args.first), checked_result(args.second)
        fixed_keys = ("image", "prediction", "model_version", "review_required")
        matching_fields = all(local[key] == container[key] for key in fixed_keys)
        confidence_delta = abs(local["confidence"] - container["confidence"])
        passed = matching_fields and confidence_delta <= 1e-5
        result = {
            "matching_fixed_fields": matching_fields,
            "confidence_difference": confidence_delta,
            "confidence_tolerance": 1e-5,
            "local_inference_time_ms": local["inference_time_ms"],
            "map_inference_time_ms": container["inference_time_ms"],
            "passed": passed,
        }
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
