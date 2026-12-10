"""Prediction task and label mapping (ABIDE: DX is ASD or TDC)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Task:
    name: str
    column: str
    classes: tuple[str, ...]    # order defines integer labels; for binary, classes[1] is positive
    description: str

    @property
    def binary(self) -> bool:
        return len(self.classes) == 2


TASKS: dict[str, Task] = {
    t.name: t
    for t in [
        Task("asd_vs_tdc", "DX", ("TDC", "ASD"), "ABIDE: autism vs typically developing controls"),
    ]
}


def select(manifest: pd.DataFrame, task: Task) -> tuple[np.ndarray, np.ndarray]:
    """Prediction task and label mapping (ABIDE: DX is ASD or TDC)."""
    mask = manifest[task.column].isin(task.classes).to_numpy()
    idx = np.flatnonzero(mask)
    mapping = {c: i for i, c in enumerate(task.classes)}
    y = manifest[task.column].iloc[idx].map(mapping).to_numpy(dtype=int)
    return idx, y
