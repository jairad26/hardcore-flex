"""
HARDCORE/FLEX — NumPy Reference Models for cocotb Verification

These reference implementations mirror the RTL modules and provide
golden outputs for testbench comparison. All computations use the
same fixed-point / integer precision as the hardware.
"""

import numpy as np
from typing import Tuple, List, Optional


# =============================================================================
# Processing Element / Systolic Array
# =============================================================================

def matmul_int8(
    weights: np.ndarray,
    activations: np.ndarray,
    accum_bits: int = 32
) -> np.ndarray:
    """
    Reference matrix multiply matching the systolic array behavior.

    Performs: C = A @ B with INT8 inputs and INT32 accumulation.

    Args:
        weights:     (M, N) int8 weight matrix (stationary in PE array)
        activations: (N, K) int8 activation matrix (streams through)
        accum_bits:  Accumulator width (default 32)

    Returns:
        (M, K) int32 result matrix
    """
    assert weights.dtype == np.int8, f"Expected int8 weights, got {weights.dtype}"
    assert activations.dtype == np.int8, f"Expected int8 activations, got {activations.dtype}"

    # Cast to int32 for accumulation (matches hardware)
    result = weights.astype(np.int32) @ activations.astype(np.int32)

    # Clip to accumulator width
    max_val = (1 << (accum_bits - 1)) - 1
    min_val = -(1 << (accum_bits - 1))
    result = np.clip(result, min_val, max_val)

    return result.astype(np.int32)


def systolic_array_tiled(
    weights: np.ndarray,
    activations: np.ndarray,
    tile_rows: int = 8,
    tile_cols: int = 8
) -> np.ndarray:
    """
    Tiled matrix multiply simulating how the systolic array processes
    matrices larger than the physical array dimensions.

    Args:
        weights:     (M, N) weight matrix
        activations: (N, K) activation matrix
        tile_rows:   Physical array rows (SA_ROWS)
        tile_cols:   Physical array cols (SA_COLS)

    Returns:
        (M, K) result matrix
    """
    M, N = weights.shape
    N2, K = activations.shape
    assert N == N2, f"Dimension mismatch: {N} vs {N2}"

    result = np.zeros((M, K), dtype=np.int32)

    for m_start in range(0, M, tile_rows):
        m_end = min(m_start + tile_rows, M)
        for k_start in range(0, K, tile_cols):
            k_end = min(k_start + tile_cols, K)
            for n_start in range(0, N, tile_cols):
                n_end = min(n_start + tile_cols, N)

                w_tile = weights[m_start:m_end, n_start:n_end]
                a_tile = activations[n_start:n_end, k_start:k_end]

                result[m_start:m_end, k_start:k_end] += (
                    w_tile.astype(np.int32) @ a_tile.astype(np.int32)
                )

    return result


# =============================================================================
# Softmax
# =============================================================================

def softmax_ref(logits: np.ndarray) -> np.ndarray:
    """
    Reference softmax with numerical stability (subtract max).

    Args:
        logits: 1D array of raw scores

    Returns:
        1D array of probabilities summing to 1.0
    """
    x = logits.astype(np.float64)
    x_max = np.max(x)
    exp_x = np.exp(x - x_max)
    return (exp_x / np.sum(exp_x)).astype(np.float32)


# =============================================================================
# Attention
# =============================================================================

def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    d_head: int,
    causal_mask: bool = True
) -> np.ndarray:
    """
    Reference scaled dot-product attention.

    score = (Q @ K^T) / sqrt(d_head)
    if causal: mask upper triangle to -inf
    attn_weights = softmax(score)
    output = attn_weights @ V

    Args:
        Q: (seq_len, d_head) query matrix
        K: (seq_len, d_head) key matrix
        V: (seq_len, d_head) value matrix
        d_head: head dimension (for scaling)
        causal_mask: apply causal (lower-triangular) mask

    Returns:
        (seq_len, d_head) attention output
    """
    seq_len = Q.shape[0]
    scale = 1.0 / np.sqrt(d_head)

    # Q @ K^T
    scores = (Q.astype(np.float64) @ K.astype(np.float64).T) * scale

    # Causal mask: upper triangle → -inf
    if causal_mask:
        mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores[mask] = -1e9

    # Row-wise softmax
    attn_weights = np.zeros_like(scores)
    for i in range(seq_len):
        attn_weights[i] = softmax_ref(scores[i])

    # Weighted sum of values
    output = attn_weights @ V.astype(np.float64)
    return output.astype(np.float32)


def multi_head_attention(
    hidden: np.ndarray,
    Wq: np.ndarray,
    Wk: np.ndarray,
    Wv: np.ndarray,
    Wo: np.ndarray,
    n_heads: int,
    d_head: int,
    attn_variant: str = "MHA",
    n_kv_heads: Optional[int] = None
) -> np.ndarray:
    """
    Reference multi-head attention with GQA/MQA support.

    Args:
        hidden:       (seq_len, d_model) input
        Wq, Wk, Wv:  projection weight matrices
        Wo:           output projection
        n_heads:      number of query heads
        d_head:       dimension per head
        attn_variant: "MHA", "GQA", or "MQA"
        n_kv_heads:   number of KV heads (for GQA)

    Returns:
        (seq_len, d_model) attention output
    """
    seq_len, d_model = hidden.shape
    hidden_f = hidden.astype(np.float64)

    # Project Q, K, V
    Q_all = hidden_f @ Wq.astype(np.float64)  # (seq_len, n_heads * d_head)
    K_all = hidden_f @ Wk.astype(np.float64)
    V_all = hidden_f @ Wv.astype(np.float64)

    # Determine KV head count
    if attn_variant == "MHA":
        n_kv = n_heads
    elif attn_variant == "MQA":
        n_kv = 1
    else:  # GQA
        n_kv = n_kv_heads or (n_heads // 4)

    # Reshape into heads
    Q_heads = Q_all.reshape(seq_len, n_heads, d_head)
    K_heads = K_all.reshape(seq_len, n_kv, d_head)
    V_heads = V_all.reshape(seq_len, n_kv, d_head)

    # Per-head attention
    outputs = []
    group_size = n_heads // n_kv
    for h in range(n_heads):
        kv_idx = h // group_size
        out_h = scaled_dot_product_attention(
            Q_heads[:, h, :],
            K_heads[:, kv_idx, :],
            V_heads[:, kv_idx, :],
            d_head
        )
        outputs.append(out_h)

    # Concat heads and project
    concat = np.concatenate(outputs, axis=-1)  # (seq_len, n_heads * d_head)
    output = concat @ Wo.astype(np.float64)

    return output.astype(np.float32)


# =============================================================================
# Expert Router
# =============================================================================

def expert_router_ref(
    hidden: np.ndarray,
    router_weights: np.ndarray,
    top_k: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reference MoE expert routing.

    logits = hidden @ router_weights
    probs = softmax(logits)
    top_k_indices, top_k_weights = top_k(probs)

    Args:
        hidden:         (d_model,) hidden state vector for one token
        router_weights: (d_model, n_experts) router projection
        top_k:          number of experts to select

    Returns:
        (logits, top_k_indices, top_k_weights)
        - logits:         (n_experts,) raw router logits
        - top_k_indices:  (top_k,) selected expert indices
        - top_k_weights:  (top_k,) routing weights for selected experts
    """
    logits = hidden.astype(np.float64) @ router_weights.astype(np.float64)
    probs = softmax_ref(logits.astype(np.float32))

    # Top-K selection
    top_indices = np.argsort(probs)[::-1][:top_k]
    top_weights = probs[top_indices]

    # Renormalize weights to sum to 1
    top_weights = top_weights / np.sum(top_weights)

    return logits.astype(np.float32), top_indices, top_weights.astype(np.float32)


# =============================================================================
# RMSNorm
# =============================================================================

def rmsnorm_ref(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Reference RMSNorm.

    y_i = (x_i / RMS(x)) * gamma_i
    RMS(x) = sqrt(mean(x^2) + eps)

    Args:
        x:     (d_model,) input vector
        gamma: (d_model,) scale weights
        eps:   epsilon for numerical stability

    Returns:
        (d_model,) normalized output
    """
    x_f = x.astype(np.float64)
    rms = np.sqrt(np.mean(x_f ** 2) + eps)
    return ((x_f / rms) * gamma.astype(np.float64)).astype(np.float32)


# =============================================================================
# Activation Functions
# =============================================================================

def silu_ref(x: np.ndarray) -> np.ndarray:
    """SiLU (Swish): y = x * sigmoid(x)"""
    x_f = x.astype(np.float64)
    return (x_f * (1.0 / (1.0 + np.exp(-x_f)))).astype(np.float32)


def gelu_ref(x: np.ndarray) -> np.ndarray:
    """GeLU (exact): y = x * Φ(x) using tanh approximation"""
    x_f = x.astype(np.float64)
    c = np.sqrt(2.0 / np.pi)
    return (0.5 * x_f * (1.0 + np.tanh(c * (x_f + 0.044715 * x_f ** 3)))).astype(np.float32)
