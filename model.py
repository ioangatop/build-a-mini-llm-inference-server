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

# Step 2 - apply_temperature
def apply_temperature(logits, temperature):
    """Scales logits by 1 / temperature; if temperature <= 0, return logits unchanged (greedy)."""
    if temperature <= 0:
        return logits

    return logits / temperature

# Step 3 - top_k_filter
import numpy as np

def top_k_filter(logits, k):
    """Mask logits outside the top-k per row to -inf."""
    if k >= logits.shape[-1]:
        return logits

    partitioned_logits = np.partition(logits, -k, axis=-1)
    threshold = partitioned_logits[..., -k, None]
    filtered_logirs = np.where(logits < threshold, -np.inf, logits)
    return filtered_logirs

