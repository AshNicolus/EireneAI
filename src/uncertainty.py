"""Uncertainty estimation utilities."""

import numpy as np


def estimate_uncertainty(probs):
    """Estimate uncertainty as 1 - max probability per sample."""
    probs = np.asarray(probs)
    if probs.ndim == 1:
        # binary classifier returns single probability
        probs = np.vstack([1 - probs, probs]).T

    max_proba = np.max(probs, axis=1)
    return 1.0 - max_proba


def compute_uncertainty(confidence, text, has_missing, has_contradiction):
    uncertain = 0

    if confidence < 0.5:
        uncertain = 1

    if len(text.split()) < 3:
        uncertain = 1

    if has_missing:
        uncertain = 1

    if has_contradiction:
        uncertain = 1

    return uncertain
