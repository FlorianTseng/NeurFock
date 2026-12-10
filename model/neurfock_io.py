"""Minimal reader for the label archives written by data/label.py."""
from pathlib import Path

import numpy as np


class Archive:
    """states.npz points at the shared operators file of its material (S and H_core)."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = np.load(path, allow_pickle=False)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.data.close()

    def operators(self):
        path = (self.path.parent / str(self.data['shared_operators_path'])).resolve()
        with np.load(path, allow_pickle=False) as data:
            return data['S'].copy(), data['H_core'].copy()
