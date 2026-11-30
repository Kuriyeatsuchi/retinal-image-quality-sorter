import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "grading"))


def make_retina(size=1200, brightness=140, vessels=True, seed=0):
    """A synthetic fundus photo: a textured orange disc on a black background."""
    rng = np.random.default_rng(seed)
    image = np.zeros((size, size, 3), np.uint8)
    centre, radius = (size // 2, size // 2), int(size * 0.45)
    cv2.circle(image, centre, radius, (40, 90, 200), -1)
    if vessels:
        for _ in range(60):
            p1 = tuple(int(v) for v in rng.integers(size * 0.1, size * 0.9, 2))
            p2 = tuple(int(v) for v in rng.integers(size * 0.1, size * 0.9, 2))
            cv2.line(image, p1, p2, (20, 40, 110), int(rng.integers(3, 9)))
        mask = np.zeros((size, size), np.uint8)
        cv2.circle(mask, centre, radius, 255, -1)
        image[mask == 0] = 0
    scale = brightness / 140
    return np.clip(image.astype(np.float32) * scale, 0, 255).astype(np.uint8)


@pytest.fixture
def retina():
    return make_retina()


@pytest.fixture
def examples_dir():
    return os.path.join(ROOT, "examples")
