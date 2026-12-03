"""Leakage-safe data splits for one-recording-per-class time series.

Consecutive samples are 2 ms apart and almost identical, so a random row split
puts near-duplicates of every test row into the training set and inflates the
scores. Every split below is therefore made of *contiguous time blocks* inside
each recording, with a purge gap (``purge`` samples) removed between training
and evaluation blocks so that filtered / RMS signals cannot bridge them.

All functions expect ``df`` sorted by trial then time (see ``data.load_measurements``)
and return positional indices into ``df``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CV_FOLDS, PURGE_SAMPLES, TARGET_COLUMN, TEST_FRACTION


def _trial_positions(df: pd.DataFrame) -> list[np.ndarray]:
    labels = df[TARGET_COLUMN].to_numpy()
    positions = np.arange(len(df))
    return [positions[labels == trial] for trial in pd.unique(labels)]


def chronological_holdout(
    df: pd.DataFrame,
    test_fraction: float = TEST_FRACTION,
    purge: int = PURGE_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Train on the past, test on the future.

    For each recording the last ``test_fraction`` of samples is the test block and
    the ``purge`` samples just before it are discarded.
    Returns ``(development_idx, test_idx)``.
    """
    dev: list[np.ndarray] = []
    test: list[np.ndarray] = []
    for pos in _trial_positions(df):
        cut = int(round(len(pos) * (1.0 - test_fraction)))
        test.append(pos[cut:])
        dev.append(pos[: max(cut - purge, 0)])
    return np.concatenate(dev), np.concatenate(test)


def blocked_purged_kfold(
    df: pd.DataFrame,
    n_splits: int = CV_FOLDS,
    purge: int = PURGE_SAMPLES,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Blocked K-fold over time with purging.

    Each recording is cut into ``n_splits`` contiguous blocks. Fold *k* validates on
    block *k* of every recording and trains on the remaining blocks, minus ``purge``
    samples on both sides of the validation block.
    """
    folds: list[tuple[list[np.ndarray], list[np.ndarray]]] = [([], []) for _ in range(n_splits)]
    for pos in _trial_positions(df):
        blocks = np.array_split(np.arange(len(pos)), n_splits)
        for k, block in enumerate(blocks):
            start, stop = int(block[0]), int(block[-1]) + 1
            local = np.arange(len(pos))
            keep = (local < start - purge) | (local >= stop + purge)
            folds[k][0].append(pos[keep])
            folds[k][1].append(pos[start:stop])
    return [(np.concatenate(tr), np.concatenate(va)) for tr, va in folds]


def temporal_tail_split(
    df: pd.DataFrame,
    fraction: float = 0.15,
    purge: int = PURGE_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Inner split used for early stopping: last ``fraction`` of each recording."""
    return chronological_holdout(df, test_fraction=fraction, purge=purge)
