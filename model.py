"""
Build a Mini LLM Inference Server

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - stable_softmax
def stable_softmax(logits):
    """Computes a numerically stable softmax over the last axis of logits."""
    scores = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return scores / np.sum(scores, axis=-1, keepdims=True)

