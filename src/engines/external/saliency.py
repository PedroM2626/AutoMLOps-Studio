"""Occlusion map: which regions of an image a classifier relies on.

A grey patch is slid over the image and the drop in the predicted class's probability is
recorded for each position. Nothing about the model's internals is needed, so it works with
any classifier that returns probabilities.
"""
import base64
import io

import numpy as np
import pandas as pd
from PIL import Image

GRID = 8
MAX_SIDE = 512


def occlusion_map(model, content: bytes, column: str = "image", grid: int = GRID):
    """(overlay image, class, drops) for one PNG/JPEG, where drops is a grid x grid array.

    `model` has predict_proba(rows) and classes_, and reads base64 images from `column`.
    """
    # Only the formats the models are trained on reach the decoder.
    original = Image.open(io.BytesIO(content), formats=("PNG", "JPEG")).convert("RGB")
    original.thumbnail((MAX_SIDE, MAX_SIDE))
    pixels = np.asarray(original)
    height, width = pixels.shape[:2]
    rows_at = np.linspace(0, height, grid + 1).astype(int)
    columns_at = np.linspace(0, width, grid + 1).astype(int)

    def encode(array):
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()

    variants = [encode(pixels)]
    for row in range(grid):
        for position in range(grid):
            covered = pixels.copy()
            covered[rows_at[row]:rows_at[row + 1], columns_at[position]:columns_at[position + 1]] = 128
            variants.append(encode(covered))

    scores = np.asarray(model.predict_proba(pd.DataFrame({column: variants})), dtype=float)
    winner = int(scores[0].argmax())
    drops = np.clip(scores[0, winner] - scores[1:, winner], 0, None).reshape(grid, grid)

    strength = drops / drops.max() if drops.max() > 0 else drops
    heat = Image.fromarray(np.uint8(strength * 255)).resize((width, height), Image.Resampling.BICUBIC)
    alpha = np.asarray(heat, dtype=float)[..., None] / 255 * 0.6
    overlay = pixels * (1 - alpha) + np.array([255, 0, 0]) * alpha
    return Image.fromarray(np.uint8(overlay)), model.classes_[winner], drops
