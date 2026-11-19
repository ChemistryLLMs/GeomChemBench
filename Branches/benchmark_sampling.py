"""Shared sampling helpers for benchmark builders."""

from __future__ import annotations

import random


def balanced_positions(n_samples: int, n_options: int, rng: random.Random) -> list[int]:
    """Return answer positions that are class-balanced but not index-predictable.

    A plain ``index % n_options`` round-robin is perfectly balanced and
    perfectly guessable: the published answer key becomes a function of the
    sample number, and any prefix of the file is skewed by construction.
    Drawing from a shuffled balanced multiset keeps the exact counts while
    removing the correlation with position.
    """
    if n_options < 1:
        raise ValueError("n_options must be positive")
    positions = [index % n_options for index in range(n_samples)]
    rng.shuffle(positions)
    return positions


def place_answer(distractors: list, answer, position: int) -> list:
    """Insert ``answer`` at ``position`` among ``distractors``."""
    return distractors[:position] + [answer] + distractors[position:]
