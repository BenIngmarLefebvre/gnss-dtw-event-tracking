import numpy as np
from scipy.interpolate import CubicSpline



def add_correlated_noise(sig, rho=0.9, noise_std=0.1, seed=None):
    #return sig
    """Adds AR(1) correlated noise to sig.
    rho       – AR(1) autocorrelation. 0 = white noise, →1 = smooth/persistent.
    noise_std – noise amplitude as a fraction of signal std.
                0.1 → noise std = 10% of signal std  (quiet)
                1.0 → noise std = 100% of signal std (very noisy)
    """
    rng = np.random.default_rng(seed)
    n = len(sig)
    w = rng.standard_normal(n).astype(np.float32)
    e = np.empty(n, dtype=np.float32)
    e[0] = w[0]
    for t in range(1, n):
        e[t] = rho * e[t-1] + np.sqrt(1.0 - rho**2) * w[t]
    e /= (np.std(e) + 1e-12)          # unit std
    e *= noise_std * float(np.std(sig))  # scale to fraction of signal std
    return (sig + e).astype(np.float32)

# ────────────────────────────────────────────────────────────────────────────
def sliding_windows(x, win_len, step):
    return [x[i:i+win_len] for i in range(0, len(x) - win_len + 1, step)]

def dtw_similarity(x, y):
    x = (x - x.mean()) / x.std()
    y = (y - y.mean()) / y.std()
    dist, path, _ = dtw_cpu_with_path_numba(x, y, penalty=PENALTY, return_path=True)
    return 1-dist / len(x) 
    #return(dist)

def xcorr_similarity(x, y):
    x = (x - x.mean()) / x.std()
    y = (y - y.mean()) / y.std()
    corr = np.correlate(x, y, mode="full")
    norm = np.sqrt(np.sum(x**2) * np.sum(y**2))
    return float(np.max(np.abs(corr / norm))) if norm > 0 else 0.0

def smooth_warp(sig, max_deviation, n_knots=10, seed=None):
    rng = np.random.default_rng(seed)
    n = len(sig)
    t = np.linspace(0, 1, n)
    knot_t = np.linspace(0, 1, n_knots)
    disp = rng.uniform(-max_deviation, max_deviation, n_knots)
    disp[0]  = 0.0
    disp[-1] = 0.0
    disp_spline = CubicSpline(knot_t, disp, bc_type="natural")
    disp_dense  = disp_spline(t)
    velocity    = np.exp(disp_dense)
    velocity    = np.maximum(velocity, 1e-6)   # <-- fix
    dt          = np.diff(t, prepend=0)
    t_warp      = np.cumsum(velocity * dt)
    t_warp      = (t_warp - t_warp[0]) / (t_warp[-1] - t_warp[0])
    cs          = CubicSpline(t_warp, t, bc_type="clamped")
    t_src       = np.clip(cs(t), 0, 1)
    return np.interp(t_src, t, sig).astype(np.float32)

