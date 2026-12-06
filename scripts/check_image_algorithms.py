"""Reproduce Lab 1 filter math with NumPy when the SDK and scikit-image are unavailable."""

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image


def convolve_axis(image, weights, axis, mode):
    radius = len(weights) // 2
    padding = [(0, 0)] * image.ndim
    padding[axis] = (radius, radius)
    windows = sliding_window_view(np.pad(image, padding, mode=mode), len(weights), axis=axis)
    return np.sum(windows * weights, axis=-1)


def sobel(image):
    edge = np.array([-1, 0, 1])
    smooth = np.array([1, 2, 1]) / 4
    magnitude_squared = np.zeros_like(image)
    for derivative_axis in range(image.ndim):
        component = image
        for axis in range(image.ndim):
            weights = edge if axis == derivative_axis else smooth
            component = convolve_axis(component, weights, axis, "symmetric")
        magnitude_squared += component**2
    return np.sqrt(magnitude_squared) / np.sqrt(image.ndim)


def median(image, shape):
    padding = tuple((length // 2, length // 2) for length in shape)
    windows = sliding_window_view(np.pad(image, padding, mode="edge"), shape)
    return np.median(windows, axis=(-3, -2, -1))


def save_gaussian(image, output):
    sigma = 0.2
    radius = int(4 * sigma + 0.5)
    positions = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (positions / sigma) ** 2)
    kernel /= kernel.sum()
    for axis in (0, 1):
        image = convolve_axis(image, kernel, axis, "edge")
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((image * 255).astype(np.uint8)).save(output)


def main():
    root = Path(__file__).resolve().parents[1]
    with Image.open(root / "inputs/brain_mr_input.jpg") as source:
        image = np.asarray(source.convert("RGB"), dtype=np.float64) / 255
    edges = sobel(image)
    baseline = median(edges, (3, 3, 3))
    modified = np.clip(median(edges, (5, 5, 1)), 0, 0.12)
    for name, result in (("baseline", baseline), ("modified", modified)):
        output = root / "evidence" / "lab1_numpy" / f"{name}.png"
        save_gaussian(result, output)
        print(f"{output.relative_to(root)}: shape {result.shape}, max before Gaussian {result.max():.8f}")


if __name__ == "__main__":
    main()
