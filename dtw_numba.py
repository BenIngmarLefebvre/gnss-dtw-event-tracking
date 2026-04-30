from numba import njit
import numpy as np
from numba import prange


INF32 = np.float32(1e20)


@njit(fastmath=True, inline="always", cache=True)
def _dtw_core_fast(x, y, prev_row, curr_row, penalty):

    L1 = x.shape[0]
    L2 = y.shape[0]

    pen = np.float32(penalty)

    for j in range(L2 + 1):
        prev_row[j] = 0.0

    for i in range(L1):

        xi = x[i]
        curr_row[0] = INF32

        for j in range(L2):

            diff = xi - y[j]
            d = diff * diff

            diag = prev_row[j]
            up   = prev_row[j + 1] + pen
            left = curr_row[j] + pen

            curr_row[j + 1] = d + min(diag, up, left)

        # swap references (O(1))
        tmp = prev_row
        prev_row = curr_row
        curr_row = tmp

    best = prev_row[1]
    for j in range(2, L2 + 1):
        if prev_row[j] < best:
            best = prev_row[j]

    return np.sqrt(best)

    

@njit(fastmath=True, parallel=False, cache=True)
def dtw_batch_numba(t1, Y, penalty):

    x = np.asarray(t1, dtype=np.float32)
    N = Y.shape[0]
    L2 = Y.shape[1]
    out = np.empty(N, dtype=np.float32)

    for k in prange(N):          # ← only change
        prev_row = np.empty(L2 + 1, dtype=np.float32)
        curr_row = np.empty(L2 + 1, dtype=np.float32)
        out[k] = _dtw_core_fast(x, Y[k], prev_row, curr_row, penalty)

    return out






@njit(fastmath=True, cache=True)
def dtw_cpu_with_path_numba(event, other,
                            penalty=0.0,
                            return_matrix=False,
                            return_path=False):
    x = np.asarray(event, dtype=np.float32)
    y = np.asarray(other, dtype=np.float32)
    L1 = x.shape[0]
    L2 = y.shape[0]
    pen = np.float32(penalty)

    C = np.empty((L1 + 1, L2 + 1), dtype=np.float32)
    moves = np.empty((L1 + 1, L2 + 1), dtype=np.int8)

    # ---------- INIT ----------
    for i in range(L1 + 1):
        for j in range(L2 + 1):
            C[i, j] = INF32
    for j in range(L2 + 1):
        C[0, j] = np.float32(0.0)

    # ---------- FORWARD ----------
    for i in range(L1):
        xi = x[i]
        for j in range(L2):
            diff = xi - y[j]
            d = diff * diff
            diag  = C[i,     j    ]
            x_rep = C[i,     j + 1] + pen
            y_rep = C[i + 1, j    ] + pen
            if diag <= x_rep and diag <= y_rep:
                C[i + 1, j + 1] = d + diag
                moves[i + 1, j + 1] = np.int8(0)
            elif x_rep <= y_rep:
                C[i + 1, j + 1] = d + x_rep
                moves[i + 1, j + 1] = np.int8(1)
            else:
                C[i + 1, j + 1] = d + y_rep
                moves[i + 1, j + 1] = np.int8(2)

    # ---------- BEST END ----------
    j_end = 1
    best = C[L1, 1]
    for j in range(2, L2 + 1):
        if C[L1, j] < best:
            best = C[L1, j]
            j_end = j
    dist = np.sqrt(best)

    # ---------- BACKTRACKING ----------
    path = np.empty((0, 2), dtype=np.int32)
    if return_path:
        path = np.empty((L1 + L2, 2), dtype=np.int32)
        i = L1
        j = j_end
        k = 0
        while i > 0 and j > 0:
            path[k, 0] = i - 1
            path[k, 1] = j - 1
            k += 1
            m = moves[i, j]
            if m == np.int8(0):
                i -= 1
                j -= 1
            elif m == np.int8(1):
                i -= 1
            else:
                j -= 1
        while i > 0:
            path[k, 0] = i - 1
            path[k, 1] = 0
            k += 1
            i -= 1
        path = path[:k][::-1].copy()
    # ---------- MATRIX ----------
    D = np.empty((0, 0), dtype=np.float32)
    if return_matrix:
        D = C.copy()
    
    return dist, path, D