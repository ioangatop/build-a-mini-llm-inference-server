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

# Step 4 - top_p_filter
def top_p_filter(logits, p):
    """Keep the smallest set of tokens whose cumulative probability reaches p."""
    if p >= 1.0:
        return logits

    # get the scores and the sorted indices and values
    probs = stable_softmax(logits)
    sorted_indices = np.argsort(-probs, axis=-1)
    sorted_probs = np.take_along_axis(probs, sorted_indices, axis=-1)

    # compute the prefix sum and keep the token crossing the threshold
    prefix_sum = np.cumsum(sorted_probs, axis=-1)
    sorted_mask = prefix_sum - sorted_probs >= p

    # map the mask back to the original token positions
    mask = np.zeros_like(logits, dtype=bool)
    np.put_along_axis(mask, sorted_indices, sorted_mask, axis=-1)
    return np.where(mask, -np.inf, logits)

# Step 5 - sample_from_probs
def sample_from_probs(probs, rng):
    """Draws a single token id from the categorical distribution probs using rng."""
    vocab_size = probs.shape[0]
    token_id = rng.choice(vocab_size, p=probs)
    return int(token_id)

# Step 6 - greedy_select
def greedy_select(logits):
    """Returns the index of the maximum logit (ties -> lowest index)"""
    return np.argmax(logits)

# Step 7 - build_vocab
def build_vocab(corpus, special_tokens):
    """Builds a character-level vocab; specials get the lowest ids, then sorted unique chars."""
    unique_chars = sorted(set("".join(corpus)))
    id_to_token = special_tokens + unique_chars
    token_to_id = {token: idx for idx, token in enumerate(id_to_token)}
    return dict(token_to_id=token_to_id, id_to_token=id_to_token)

