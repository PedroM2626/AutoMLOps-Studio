"""Task-specific scoring helpers for the classical engine."""
import numpy as np


def calculate_c_index(event_indicator, event_time, risk_scores):
    """Calculates Concordance Index (C-Index) for Survival Analysis."""
    try:
        e = np.asarray(event_indicator, dtype=bool)
        t = np.asarray(event_time, dtype=float)
        r = np.asarray(risk_scores, dtype=float)
        n = len(t)
        if n < 2 or e.sum() == 0:
            return 0.5
        concordant = 0.0
        permissible = 0.0
        for i in range(n):
            if not e[i]:
                continue
            for j in range(n):
                if t[i] < t[j]:
                    permissible += 1.0
                    if r[i] > r[j]:
                        concordant += 1.0
                    elif r[i] == r[j]:
                        concordant += 0.5
        return float(concordant / permissible) if permissible > 0 else 0.5
    except Exception:
        return 0.5

def calculate_qini_score(treatment, outcome, uplift_scores):
    """Normalised area between the model's Qini curve and the random-targeting line.

    The old version summed the cumulative Qini curve, which is monotone positive,
    so the raw area was always large and np.clip turned every ranking - random
    included - into exactly 1.0. Optuna was therefore ranking uplift models by a
    constant. This returns ~0 for a random ranking, positive for a useful one and
    negative when targeting people the wrong way round.
    """
    try:
        t = np.asarray(treatment, dtype=float).ravel()
        y = np.asarray(outcome, dtype=float).ravel()
        s = np.asarray(uplift_scores, dtype=float).ravel()
        if not (len(t) == len(y) == len(s)) or len(t) < 2:
            return 0.0
        if not np.any(t == 1) or not np.any(t == 0):
            return 0.0

        def qini_curve(order):
            ts, ys = t[order], y[order]
            cum_nt = np.cumsum(ts)
            cum_nc = np.cumsum(1.0 - ts)
            cum_yt = np.cumsum(ys * ts)
            cum_yc = np.cumsum(ys * (1.0 - ts))
            return cum_yt - cum_yc * (cum_nt / np.maximum(cum_nc, 1.0))

        def area(curve):
            return float(np.trapezoid(curve, dx=1.0))

        model_curve = qini_curve(np.argsort(-s, kind='stable'))
        # Perfect targeting reads the incremental response straight off the observed
        # labels; it only normalises the scale, it is never returned as a score.
        perfect_curve = qini_curve(np.argsort(-(y * t - y * (1.0 - t)), kind='stable'))
        random_line = np.linspace(0.0, float(model_curve[-1]), len(model_curve))

        denominator = area(perfect_curve) - area(random_line)
        if abs(denominator) < 1e-12:
            return 0.0
        return float(np.clip((area(model_curve) - area(random_line)) / denominator, -1.0, 1.0))
    except Exception:
        return 0.0
