"""Image datasets for the external engines: one table with the file paths and the labels."""
from __future__ import annotations

import os
import zipfile

import pandas as pd

from src.engines.external.serving_model import IMAGE_EXTENSIONS

IMAGE_COLUMN = "image"
LABEL_COLUMN = "label"


def extract_archive(archive_path: str, destination: str) -> str:
    """Unzip the images (only those) under `destination` and return the folder that holds them.

    Member names come from an uploaded file, so each one is resolved and has to stay inside
    the destination.
    """
    root = os.path.realpath(destination)
    os.makedirs(root, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.lower().endswith(IMAGE_EXTENSIONS):
                continue
            target = os.path.realpath(os.path.join(root, member.filename))
            if not target.startswith(root + os.sep):
                raise ValueError(f"The archive has an entry outside its own folder: {member.filename}")
            archive.extract(member, root)
    folder = root
    while True:
        entries = [entry for entry in os.scandir(folder)]
        # A zip of one folder is the folder itself, not a dataset with a single class.
        if len(entries) == 1 and entries[0].is_dir():
            folder = entries[0].path
            continue
        return folder


def _index(folder: str) -> dict[str, str]:
    """Every way a table may refer to an image: relative path or bare file name."""
    found, repeated = {}, set()
    for current, _, names in os.walk(folder):
        for name in names:
            if not name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            path = os.path.join(current, name)
            found[os.path.relpath(path, folder).replace(os.sep, "/").lower()] = path
            if name.lower() in found and found[name.lower()] != path:
                repeated.add(name.lower())
            found.setdefault(name.lower(), path)
    for name in repeated:
        found.pop(name, None)
    return found


def resolve_paths(values: pd.Series, folder: str) -> pd.Series:
    """Turn the image names of a table into paths of the extracted archive."""
    index = _index(folder)
    root = os.path.basename(folder.rstrip("/\\")).lower() + "/"

    def lookup(value):
        key = str(value).replace("\\", "/").strip().lower().removeprefix("./")
        return index.get(key) or index.get(key.removeprefix(root))

    paths = values.map(lookup)
    if paths.isna().any():
        missing = values[paths.isna()].astype(str).unique()[:3]
        raise ValueError(f"{int(paths.isna().sum())} rows name an image that is not in the archive "
                         f"(or is there twice), for example: {', '.join(missing)}")
    return paths


def frame_from_class_folders(folder: str) -> pd.DataFrame:
    """One sub-folder per class, the layout the Vision Studio already uses."""
    rows = []
    for entry in sorted(os.scandir(folder), key=lambda item: item.name):
        if entry.is_dir():
            rows += [{IMAGE_COLUMN: path, LABEL_COLUMN: entry.name} for path in sorted(set(_index(entry.path).values()))]
    frame = pd.DataFrame(rows, columns=[IMAGE_COLUMN, LABEL_COLUMN])
    if frame[LABEL_COLUMN].nunique() < 2:
        raise ValueError("Image classification needs at least two folders with images, one per class.")
    return frame


def frame_from_label_table(folder: str, csv_path: str) -> tuple[pd.DataFrame, list[str]]:
    """First column: file name. Every other column: one 0/1 label."""
    table = pd.read_csv(csv_path)
    labels = [str(column) for column in table.columns[1:]]
    if len(labels) < 2:
        raise ValueError("Multi-label images need a CSV with the file name and at least two label columns.")
    table.columns = [IMAGE_COLUMN, *labels]
    table[IMAGE_COLUMN] = resolve_paths(table[IMAGE_COLUMN], folder)
    return table, labels
