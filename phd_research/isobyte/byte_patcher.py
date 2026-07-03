"""Entropy-budget byte patchers.

Excerpt from a larger private research codebase (isobyte) — included here as a
self-contained example. Only depends on numpy and numba, so it runs standalone.

Public API
----------
segment_bytes : Iso-Information Tokenisation (IIT) patcher — scores each candidate
                cut by entropy-at-cut x a sigmoid gate on the patch's running
                information budget. Accepts an optional max_patch_bytes hard
                length cap.

Input contract
--------------
Units: all surprisal/entropy/budget quantities (surprise_values, score_values,
max_surprise, x0, w) are in bits, matching a byte-level entropy model's per-byte
loss (see entropy.py in this folder for that model).

score_values: separate per-position scoring signal used as the entropy-at-cut term
`e`. When provided, used verbatim (no implicit shift). To replicate the default
signal's next-byte alignment with a different array, the caller must pre-shift:
    score_values = np.append(pred_entropy_bits[1:], 200.0)
Passing pred_entropy_bits unshifted scores each candidate against the entropy of the
current patch's last byte rather than the next patch's first byte — a silent behaviour
change from what the default x0/w were tuned against.
"""

import numpy as np
from numba import njit


# ──────────────────────────────────────────────────────────────────────────────
# IIT patcher: entropy-at-cut × sigmoid budget gate
# ──────────────────────────────────────────────────────────────────────────────

@njit
def fast_segmentation_loop(
    N, max_surprise, x0, w,
    cum_np, base_scores_np, is_valid_np, max_patch_bytes,
):
    inv_w = 1.0 / w

    boundaries = np.zeros(N + 1, dtype=np.int32)
    patch_entropies = np.zeros(N + 1, dtype=np.float32)

    boundaries[0] = 0
    count = 0
    start_idx = 0

    while start_idx < N:
        surprise_start = cum_np[start_idx - 1] if start_idx > 0 else 0.0
        target_ent = surprise_start + max_surprise

        end_idx = np.searchsorted(cum_np, target_ent, side='right')
        if end_idx >= N:
            end_idx = N

        # Hard byte-length cap, composed as a min with the entropy-budget horizon.
        end_idx = min(end_idx, start_idx + max_patch_bytes)

        if end_idx <= start_idx + 1:
            split_idx = start_idx + 1
        else:
            best_score = -1e9
            best_local_idx = 0

            for i in range(end_idx - start_idx):
                if is_valid_np[start_idx + i + 1]:
                    x = cum_np[start_idx + i] - surprise_start
                    m = 1.0 / (1.0 + np.exp(-(x + x0 - max_surprise) * inv_w))
                    score = base_scores_np[start_idx + i] * m
                    if score > best_score:
                        best_score = score
                        best_local_idx = i

            split_idx = start_idx + best_local_idx + 1

        # UTF-8 fall-forward applies to both branches: the single-byte-patch
        # fallback (max_patch_bytes < 4 forces this path on continuation-byte
        # runs, with no validity guard of its own) and the scoring-loop default
        # (all candidates in the window invalid). No-op when already valid.
        while split_idx < N and not is_valid_np[split_idx]:
            split_idx += 1

        count += 1
        boundaries[count] = split_idx
        patch_entropies[count - 1] = float(cum_np[split_idx - 1] - surprise_start)

        start_idx = split_idx

    return boundaries[:count + 1], patch_entropies[:count]


def segment_bytes(
    data_bytes: np.ndarray,
    surprise_values: np.ndarray,
    max_surprise: float = 32.0,
    x0: float = 7.0,
    w: float = 0.5,
    score_values: np.ndarray = None,
    max_patch_bytes: int | None = None,
):
    """Segment using score(t) = e[t] * sigmoid((x_t + x0 - max_surprise) / w).

    All of surprise_values, score_values, max_surprise, x0, and w are in bits.
    Defaults (x0=7, w=0.5, max_surprise=32) are the winning operating point from a
    Pareto sweep over patch-statistic trade-offs (information-content variance vs.
    entropy-at-cut), computed directly from a trained entropy model with no
    downstream training required to select them.

    score_values overrides the default e signal (surprise_values[i+1] shift); the
    caller must pre-shift to preserve next-byte alignment (see module docstring).

    max_patch_bytes caps each patch's raw byte count, composed as a min with the
    entropy-budget horizon. Off by default; existing callers are byte-identical.
    """
    assert w > 0, "w must be positive"
    N = data_bytes.shape[0]

    if N == 0:
        return [0], []

    e = np.empty(N, dtype=np.float32)
    if score_values is not None:
        e[:] = score_values
    else:
        e[:-1] = surprise_values[1:]
    e[-1] = 200.0

    is_valid_start = (data_bytes & 0xC0) != 0x80
    is_valid_start_padded = np.append(is_valid_start, True)

    cum_surprise = np.cumsum(surprise_values)

    # Numba njit needs a concrete int; N+1 never binds (no patch can exceed N bytes).
    cap = max_patch_bytes if max_patch_bytes is not None else N + 1

    b_arr, e_arr = fast_segmentation_loop(
        N, max_surprise, x0, w,
        cum_surprise, e.astype(np.float64), is_valid_start_padded, cap,
    )

    return b_arr.tolist(), e_arr.tolist()


if __name__ == "__main__":
    text = "<Daenerys_Targaryen_is_in_Game_of_Thrones,_a_fantasy_epic_by_George_R.R._Martin.>"
    surprise = np.array([0, 3.4, 2.2, 2.4, 2.8, 1.6, 0.1, 0.2, 0.1, 0.4, 1.1, 0.3,
                         0.2, 0.1, 0, 0, 0, 0, 0, 1, 3.8, 0.5, 0.1, 2.4, 0.5, 1.3,
                         2.9, 1.8, 1.5, 0.4, 0.3, 1.8, 0, 0, 0.5, 0.2, 0, 0, 0, 0,
                         0, 1.3, 0, 3.2, 1.4, 3.1, 1.8, 1.9, 1.5, 0, 0, 0.7, 0.4,
                         2.9, 1.2, 0.1, 0.4, 0.5, 2.5, 1.5, 0, 3.4, 1.9, 0.9, 0.7,
                         0.1, 0.3, 0.1, 0.2, 0.5, 0.7, 0.2, 0, 0, 0, 0, 0, 0, 0,
                         1.3, 0.4], dtype=np.float32)
    data_bytes = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    score_values = np.append(surprise[1:], 200.0)

    print("--- IIT patcher (segment_bytes) ---")
    boundaries, patch_entropies = segment_bytes(
        data_bytes, surprise, max_surprise=8.0, score_values=score_values,
    )
    for i in range(len(boundaries) - 1):
        patch = data_bytes[boundaries[i]:boundaries[i + 1]].tobytes()
        print(f"{patch.decode('utf-8')} -- (entropy: {patch_entropies[i]:.2f})")
