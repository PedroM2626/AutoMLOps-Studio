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


def holdout_metrics(task_type, y_true, y_pred, probabilities=None, labels=None):
    """Score predictions on held-out rows, with the same formulas for every engine.

    `y_true` / `y_pred` are 1-D, or (rows, targets) for the multi-target tasks. For a
    classifier, `probabilities` is (rows, classes) with its columns in the order of `labels`.
    A metric that is not defined for the rows (ROC AUC with a single class, for example) is
    left out instead of being reported as a made-up number.
    """
    from sklearn import metrics as skm

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    result = {}

    if task_type in ('classification', 'image_classification', 'forecast_classification'):
        y_true, y_pred = y_true.ravel(), y_pred.ravel()
        result['accuracy'] = skm.accuracy_score(y_true, y_pred)
        result['balanced_accuracy'] = skm.balanced_accuracy_score(y_true, y_pred)
        for name, scorer in (('precision', skm.precision_score), ('recall', skm.recall_score),
                             ('f1', skm.f1_score)):
            result[name] = scorer(y_true, y_pred, average='weighted', zero_division=0)
        result['kappa'] = skm.cohen_kappa_score(y_true, y_pred)
        result['mcc'] = skm.matthews_corrcoef(y_true, y_pred)
        if probabilities is not None and labels is not None and len(np.unique(y_true)) > 1:
            probabilities = np.asarray(probabilities, dtype=float)
            # scikit-learn wants the probability columns in sorted label order.
            order = np.argsort(np.asarray(labels))
            sorted_labels, scores = np.asarray(labels)[order], probabilities[:, order]
            try:
                if len(sorted_labels) == 2:
                    result['roc_auc'] = skm.roc_auc_score(y_true == sorted_labels[1], scores[:, 1])
                else:
                    result['roc_auc'] = skm.roc_auc_score(y_true, scores, multi_class='ovr', labels=sorted_labels)
                result['log_loss'] = skm.log_loss(y_true, scores, labels=sorted_labels)
            except ValueError:
                pass
        result['confusion_matrix'] = skm.confusion_matrix(y_true, y_pred).tolist()

    elif task_type in ('multi_label', 'image_multi_label'):
        result['subset_accuracy'] = skm.accuracy_score(y_true, y_pred)
        result['f1_micro'] = skm.f1_score(y_true, y_pred, average='micro', zero_division=0)
        result['precision_micro'] = skm.precision_score(y_true, y_pred, average='micro', zero_division=0)
        result['recall_micro'] = skm.recall_score(y_true, y_pred, average='micro', zero_division=0)
        result['hamming_loss'] = skm.hamming_loss(y_true, y_pred)

    elif task_type == 'multi_task':
        y_true, y_pred = y_true.reshape(len(y_true), -1), y_pred.reshape(len(y_pred), -1)
        columns = range(y_true.shape[1])
        result['accuracy'] = float(np.mean([skm.accuracy_score(y_true[:, c], y_pred[:, c]) for c in columns]))
        result['f1'] = float(np.mean([
            skm.f1_score(y_true[:, c], y_pred[:, c], average='weighted', zero_division=0) for c in columns
        ]))
        result['hamming_loss'] = float(np.mean([skm.hamming_loss(y_true[:, c], y_pred[:, c]) for c in columns]))

    elif task_type in ('regression', 'forecast', 'ranking', 'multi_regression'):
        result['rmse'] = float(np.sqrt(skm.mean_squared_error(y_true, y_pred)))
        result['mae'] = skm.mean_absolute_error(y_true, y_pred)
        result['median_ae'] = skm.median_absolute_error(y_true, y_pred)
        result['r2'] = skm.r2_score(y_true, y_pred)
        result['explained_variance'] = skm.explained_variance_score(y_true, y_pred)
        result['mape'] = skm.mean_absolute_percentage_error(y_true, y_pred)
        if task_type == 'multi_regression' and y_true.ndim == 2 and y_pred.ndim == 2:
            result['n_outputs'] = int(y_true.shape[1])
            result['per_output_r2'] = [float(skm.r2_score(y_true[:, c], y_pred[:, c]))
                                       for c in range(y_true.shape[1])]
        if task_type == 'ranking' and len(y_true) > 1:
            truth = y_true.ravel().astype(float)
            shift = min(float(truth.min()), 0.0)
            result['ndcg'] = float(skm.ndcg_score([truth - shift], [y_pred.ravel()]))
        if np.min(y_true) >= 0:
            result['msle'] = skm.mean_squared_log_error(y_true, np.clip(y_pred, 0, None))
    return {name: value if isinstance(value, (list, int)) else float(value) for name, value in result.items()}


# Metrics where a smaller number is better; the UI and the job score flip their sign.
LOWER_IS_BETTER = frozenset({
    'rmse', 'mae', 'median_ae', 'mape', 'msle', 'log_loss', 'hamming_loss', 'poisson_deviance', 'gamma_deviance',
})


def holdout_signature(frame, target):
    """Short id of the held-out rows. Two jobs can be compared only when it is the same."""
    import hashlib

    import pandas as pd

    if frame is None or len(frame) == 0:
        return None
    columns = sorted(map(str, frame.columns))
    normalised = frame.rename(columns=str)[columns].astype(str)
    digest = hashlib.sha256(repr((columns, target)).encode('utf-8'))
    digest.update(pd.util.hash_pandas_object(normalised, index=False).to_numpy().tobytes())
    return digest.hexdigest()[:12]
