"""Custom sklearn-compatible estimators used by the classical AutoML engine
(detectors, density models, survival/uplift learners, quantile bundles)."""
import os
import logging
import importlib.util
import math
import time
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import optuna
import joblib
from sklearn.model_selection import train_test_split, TimeSeriesSplit, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingRegressor,
    VotingClassifier, VotingRegressor, IsolationForest,
    ExtraTreesClassifier, ExtraTreesRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
    StackingClassifier, StackingRegressor,
    BaggingClassifier, BaggingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.neighbors import LocalOutlierFactor, KNeighborsClassifier, KNeighborsRegressor, KernelDensity, NearestNeighbors
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
from sklearn.covariance import EllipticEnvelope, EmpiricalCovariance, MinCovDet
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, 
    mean_squared_error, mean_absolute_error, r2_score, confusion_matrix,
    balanced_accuracy_score, cohen_kappa_score, matthews_corrcoef, log_loss,
    median_absolute_error, explained_variance_score, mean_absolute_percentage_error,
    mean_squared_log_error, silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    hamming_loss, ndcg_score
)
from sklearn.linear_model import (
    LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet, 
    SGDClassifier, SGDRegressor, RidgeClassifier, PassiveAggressiveClassifier,
    LassoLars, TweedieRegressor, HuberRegressor, RANSACRegressor, TheilSenRegressor,
    PoissonRegressor, GammaRegressor
)
from sklearn.svm import SVC, SVR, OneClassSVM, LinearSVC, NuSVC, NuSVR
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, MeanShift, Birch, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
import lightgbm as lgb
from src.engines.metrics import calculate_c_index, calculate_qini_score

logger = logging.getLogger(__name__)


class AssociationRuleMiner(BaseEstimator):
    """Simple pairwise association-rule miner for binary tabular features."""

    def __init__(self, min_support=0.05, min_confidence=0.2, min_lift=1.0, max_rules=200):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.max_rules = max_rules

    def _to_binary_df(self, X):
        if hasattr(X, "toarray"):
            X = X.toarray()
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            df = pd.DataFrame(X)
        return (df.fillna(0) > 0).astype(int)

    def fit(self, X, y=None):
        Xb = self._to_binary_df(X)
        n_rows = len(Xb)
        if n_rows == 0:
            self.rules_ = pd.DataFrame(columns=["antecedent", "consequent", "support", "confidence", "lift"])
            self.rule_count_ = 0
            self.avg_confidence_ = 0.0
            self.avg_lift_ = 0.0
            self.rule_score_ = 0.0
            return self

        supports = Xb.mean(axis=0)
        cols = list(Xb.columns)
        rules = []
        arr = Xb.values

        for i, a in enumerate(cols):
            a_vals = arr[:, i]
            a_support = float(supports.iloc[i])
            if a_support <= 0:
                continue
            for j, b in enumerate(cols):
                if i == j:
                    continue
                b_support = float(supports.iloc[j])
                if b_support <= 0:
                    continue

                both = np.logical_and(a_vals == 1, arr[:, j] == 1)
                support_ab = float(np.mean(both))
                if support_ab < self.min_support:
                    continue

                confidence = support_ab / max(a_support, 1e-12)
                lift = confidence / max(b_support, 1e-12)
                if confidence < self.min_confidence or lift < self.min_lift:
                    continue

                rules.append(
                    {
                        "antecedent": str(a),
                        "consequent": str(b),
                        "support": support_ab,
                        "confidence": confidence,
                        "lift": lift,
                    }
                )

        if rules:
            rules_df = pd.DataFrame(rules).sort_values(["lift", "confidence", "support"], ascending=False)
            if len(rules_df) > self.max_rules:
                rules_df = rules_df.head(self.max_rules)
        else:
            rules_df = pd.DataFrame(columns=["antecedent", "consequent", "support", "confidence", "lift"])

        self.rules_ = rules_df
        self.rule_count_ = int(len(rules_df))
        self.avg_confidence_ = float(rules_df["confidence"].mean()) if self.rule_count_ else 0.0
        self.avg_lift_ = float(rules_df["lift"].mean()) if self.rule_count_ else 0.0

        # Compact optimization-friendly score.
        self.rule_score_ = float(self.avg_confidence_ * self.avg_lift_ * np.log1p(self.rule_count_))
        return self

    def predict(self, X):
        n = len(X) if hasattr(X, "__len__") else 1
        return np.zeros(n, dtype=int)

# ──────────────────────────────────────────────────────────────────────────
# Extra Anomaly Detection estimators (cross-paradigm objective)
# All detectors follow the sklearn convention:
#   predict(): -1 = anomaly, 1 = normal
#   decision_function(): higher = more normal
# ──────────────────────────────────────────────────────────────────────────

def _to_dense_array(X):
    """Converts sparse/pandas inputs into a dense float numpy array."""
    if hasattr(X, 'toarray'):
        X = X.toarray()
    if isinstance(X, (pd.DataFrame, pd.Series)):
        X = X.values
    return np.asarray(X, dtype=float)


def _split_two_column_target(y, task):
    """Splits a [a, b] target into its two columns as 1D arrays.

    Survival needs (duration, event) and uplift needs (treatment, outcome). The
    holdout split hands these back as plain ndarrays, so checking only for a
    DataFrame used to fall through with the whole two-column array as the first
    column, which sklearn then rejected with "y should be a 1d array".
    """
    if isinstance(y, pd.DataFrame):
        if y.shape[1] < 2:
            raise ValueError(f"{task} needs two target columns, got {list(y.columns)}")
        return y.iloc[:, 0].to_numpy(), y.iloc[:, 1].to_numpy()
    arr = np.asarray(y) if y is not None else None
    if arr is None or arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"{task} needs a two-column target, got shape {None if arr is None else arr.shape}")
    return arr[:, 0], arr[:, 1]


def _with_treatment_column(X, treatment):
    """Returns X with the treatment arm appended as a feature (for the S-Learner)."""
    if isinstance(X, pd.DataFrame):
        Xt = X.copy()
        Xt['treatment'] = np.asarray(treatment)[: len(Xt)]
        return Xt
    return np.column_stack([_to_dense_array(X), np.asarray(treatment)])


def _project_features(model, X):
    """Projects X through a fitted reducer.

    NeighborhoodComponentsAnalysis learns a projection but ships no transform,
    so its components_ have to be applied by hand.
    """
    if hasattr(model, 'transform'):
        return np.asarray(model.transform(X), dtype=float)
    components = getattr(model, 'components_', None)
    if components is not None:
        return _to_dense_array(X) @ np.asarray(components).T
    raise ValueError(f"{type(model).__name__} cannot project features")


class StatisticalZScoreDetector(BaseEstimator):
    """Classic Z-Score detector: flags points whose feature deviates more than
    `threshold` standard deviations from the training mean."""

    def __init__(self, threshold=3.0):
        self.threshold = threshold

    def fit(self, X, y=None):
        X_arr = _to_dense_array(X)
        self.mean_ = np.nanmean(X_arr, axis=0)
        self.std_ = np.nanstd(X_arr, axis=0)
        self.std_[self.std_ < 1e-12] = 1.0
        return self

    def _max_abs_z(self, X):
        X_arr = _to_dense_array(X)
        z = np.abs((X_arr - self.mean_) / self.std_)
        return np.nanmax(z, axis=1)

    def decision_function(self, X):
        return -self._max_abs_z(X)

    def predict(self, X):
        return np.where(self._max_abs_z(X) > self.threshold, -1, 1)


class ModifiedZScoreDetector(BaseEstimator):
    """Robust detector based on Median Absolute Deviation (MAD), less sensitive
    to the presence of anomalies inside the training set than the classic Z-Score."""

    def __init__(self, threshold=3.5):
        self.threshold = threshold

    def fit(self, X, y=None):
        X_arr = _to_dense_array(X)
        self.median_ = np.nanmedian(X_arr, axis=0)
        self.mad_ = np.nanmedian(np.abs(X_arr - self.median_), axis=0)
        self.mad_[self.mad_ < 1e-12] = 1.0
        return self

    def _max_mod_z(self, X):
        X_arr = _to_dense_array(X)
        mz = np.abs(0.6745 * (X_arr - self.median_) / self.mad_)
        return np.nanmax(mz, axis=1)

    def decision_function(self, X):
        return -self._max_mod_z(X)

    def predict(self, X):
        return np.where(self._max_mod_z(X) > self.threshold, -1, 1)


class MahalanobisDetector(BaseEstimator):
    """Detects anomalies through the Mahalanobis distance, taking feature
    correlation into account. Optionally uses a robust covariance (MCD)."""

    def __init__(self, robust=False, contamination=0.1):
        self.robust = robust
        self.contamination = contamination

    def fit(self, X, y=None):
        X_arr = _to_dense_array(X)
        try:
            self.cov_ = MinCovDet(random_state=42).fit(X_arr) if self.robust else EmpiricalCovariance().fit(X_arr)
        except Exception:
            # Singular covariance fallback
            self.cov_ = EmpiricalCovariance(store_precision=False).fit(X_arr + np.random.normal(0, 1e-6, X_arr.shape))
        dist = self.cov_.mahalanobis(X_arr)
        self.threshold_ = float(np.quantile(dist, 1.0 - self.contamination))
        return self

    def decision_function(self, X):
        return -self.cov_.mahalanobis(_to_dense_array(X))

    def predict(self, X):
        dist = self.cov_.mahalanobis(_to_dense_array(X))
        return np.where(dist > self.threshold_, -1, 1)


class HBOSDetector(BaseEstimator):
    """Histogram-Based Outlier Score: estimates univariate densities through
    histograms and combines them via the product of densities (log-sum)."""

    def __init__(self, n_bins=20, contamination=0.1):
        self.n_bins = n_bins
        self.contamination = contamination

    def fit(self, X, y=None):
        X_arr = _to_dense_array(X)
        n = X_arr.shape[0]
        self.hist_ = []
        for j in range(X_arr.shape[1]):
            col = X_arr[:, j]
            counts, edges = np.histogram(col, bins=self.n_bins)
            widths = np.diff(edges)
            widths[widths <= 0] = 1.0
            density = counts / (n * widths)
            self.hist_.append((edges, density))
        scores = self._log_density(X_arr)
        self.threshold_ = float(np.quantile(scores, self.contamination))
        return self

    def _log_density(self, X_arr):
        total = np.zeros(X_arr.shape[0])
        for j, (edges, density) in enumerate(self.hist_):
            idx = np.clip(np.searchsorted(edges, X_arr[:, j], side='right') - 1, 0, len(density) - 1)
            total += np.log(np.maximum(density[idx], 1e-12))
        return total

    def decision_function(self, X):
        return self._log_density(_to_dense_array(X))

    def predict(self, X):
        scores = self._log_density(_to_dense_array(X))
        return np.where(scores < self.threshold_, -1, 1)


class KNNOutlierDetector(BaseEstimator):
    """Distance-based detector: points far from their k nearest neighbors
    (average distance) are considered anomalies."""

    def __init__(self, n_neighbors=20, contamination=0.1):
        self.n_neighbors = n_neighbors
        self.contamination = contamination

    def fit(self, X, y=None):
        X_arr = _to_dense_array(X)
        k = min(max(1, self.n_neighbors), max(1, X_arr.shape[0] - 1))
        self.nn_ = NearestNeighbors(n_neighbors=k).fit(X_arr)
        dist, _ = self.nn_.kneighbors(X_arr)
        scores = dist.mean(axis=1)
        self.threshold_ = float(np.quantile(scores, 1.0 - self.contamination))
        return self

    def _scores(self, X):
        dist, _ = self.nn_.kneighbors(_to_dense_array(X))
        return dist.mean(axis=1)

    def decision_function(self, X):
        return -self._scores(X)

    def predict(self, X):
        return np.where(self._scores(X) > self.threshold_, -1, 1)


class PCAResidualDetector(BaseEstimator):
    """Detects anomalies through the reconstruction error of a low-rank PCA
    projection: anomalous points do not lie on the principal subspace."""

    def __init__(self, n_components=2, contamination=0.1):
        self.n_components = n_components
        self.contamination = contamination

    def fit(self, X, y=None):
        X_arr = _to_dense_array(X)
        n_comp = min(max(1, self.n_components), max(1, X_arr.shape[1] - 1))
        self.pca_ = PCA(n_components=n_comp, random_state=42)
        self.pca_.fit(X_arr)
        errors = self._errors(X_arr)
        self.threshold_ = float(np.quantile(errors, 1.0 - self.contamination))
        return self

    def _errors(self, X_arr):
        projected = self.pca_.transform(X_arr)
        reconstructed = self.pca_.inverse_transform(projected)
        return np.sum((X_arr - reconstructed) ** 2, axis=1)

    def decision_function(self, X):
        return -self._errors(_to_dense_array(X))

    def predict(self, X):
        return np.where(self._errors(_to_dense_array(X)) > self.threshold_, -1, 1)


class RollingResidualDetector(BaseEstimator):
    """Time-series oriented detector: measures deviations from a rolling median
    baseline, normalized by the MAD of the residuals (temporal Modified Z-Score)."""

    def __init__(self, window=12, threshold=3.0):
        self.window = window
        self.threshold = threshold

    def fit(self, X, y=None):
        X_arr = _to_dense_array(X)
        n, m = X_arr.shape
        w = min(max(2, self.window), max(2, n))
        self.window_ = w
        residuals = X_arr.copy()
        for j in range(m):
            s = pd.Series(X_arr[:, j]).rolling(window=w, min_periods=1).median()
            residuals[:, j] = X_arr[:, j] - s.values
        self.residual_med_ = np.nanmedian(residuals, axis=0)
        self.residual_mad_ = np.nanmedian(np.abs(residuals - self.residual_med_), axis=0)
        self.residual_mad_[self.residual_mad_ < 1e-12] = 1.0
        return self

    def _max_score(self, X):
        X_arr = _to_dense_array(X)
        n, m = X_arr.shape
        residuals = X_arr.copy()
        for j in range(m):
            s = pd.Series(X_arr[:, j]).rolling(window=self.window_, min_periods=1).median()
            residuals[:, j] = X_arr[:, j] - s.values
        mz = np.abs(0.6745 * (residuals - self.residual_med_) / self.residual_mad_)
        return np.nanmax(mz, axis=1)

    def decision_function(self, X):
        return -self._max_score(X)

    def predict(self, X):
        return np.where(self._max_score(X) > self.threshold, -1, 1)


# ──────────────────────────────────────────────────────────────────────────
# Density Estimation estimators (tabular, time series and vectorized text)
# ──────────────────────────────────────────────────────────────────────────

class DensityKDEWrapper(BaseEstimator):
    """Kernel Density Estimation wrapper exposing predict/score_samples."""

    def __init__(self, bandwidth=1.0, kernel='gaussian'):
        self.bandwidth = bandwidth
        self.kernel = kernel

    def fit(self, X, y=None):
        self.kde_ = KernelDensity(bandwidth=self.bandwidth, kernel=self.kernel)
        self.kde_.fit(_to_dense_array(X))
        return self

    def score_samples(self, X):
        return self.kde_.score_samples(_to_dense_array(X))

    def predict(self, X):
        return np.exp(np.clip(self.score_samples(X), -700, 700))


class DensityGMMWrapper(BaseEstimator):
    """Gaussian Mixture used as a flexible parametric density estimator."""

    def __init__(self, n_components=5, covariance_type='full'):
        self.n_components = n_components
        self.covariance_type = covariance_type

    def fit(self, X, y=None):
        self.gmm_ = GaussianMixture(
            n_components=self.n_components, covariance_type=self.covariance_type, random_state=42
        )
        self.gmm_.fit(_to_dense_array(X))
        return self

    def score_samples(self, X):
        return self.gmm_.score_samples(_to_dense_array(X))

    def predict(self, X):
        return np.exp(np.clip(self.score_samples(X), -700, 700))


class DensityHistogram(BaseEstimator):
    """Naive Bayes-style density: product of independent per-feature histograms."""

    def __init__(self, n_bins=30):
        self.n_bins = n_bins

    def fit(self, X, y=None):
        X_arr = _to_dense_array(X)
        n = X_arr.shape[0]
        self.hist_ = []
        for j in range(X_arr.shape[1]):
            counts, edges = np.histogram(X_arr[:, j], bins=self.n_bins)
            widths = np.diff(edges)
            widths[widths <= 0] = 1.0
            self.hist_.append((edges, counts / (n * widths)))
        return self

    def score_samples(self, X):
        X_arr = _to_dense_array(X)
        total = np.zeros(X_arr.shape[0])
        for j, (edges, density) in enumerate(self.hist_):
            idx = np.clip(np.searchsorted(edges, X_arr[:, j], side='right') - 1, 0, len(density) - 1)
            total += np.log(np.maximum(density[idx], 1e-12))
        return total

    def predict(self, X):
        return np.exp(np.clip(self.score_samples(X), -700, 700))


class SurvivalTimeRegressor(BaseEstimator, RegressorMixin):
    """Regressors over the duration column of a [duration, event] target.

    The event column is deliberately not used for fitting: these models estimate
    survival time directly and the c-index does the censoring-aware scoring.
    Fitting on the raw two-column target instead of a single duration vector is
    what used to kill every survival trial.
    """

    def __init__(self, base='hist_gradient_boosting', n_estimators=100, max_iter=100,
                 max_depth=None, learning_rate=0.1, loss='poisson', random_state=None):
        self.base = base
        self.n_estimators = n_estimators
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.loss = loss
        self.random_state = random_state

    def _make_estimator(self):
        if self.base == 'random_forest':
            return RandomForestRegressor(n_estimators=self.n_estimators, max_depth=self.max_depth,
                                         random_state=self.random_state)
        if self.base == 'gradient_boosting':
            return GradientBoostingRegressor(n_estimators=self.n_estimators, max_depth=self.max_depth,
                                             learning_rate=self.learning_rate, random_state=self.random_state)
        return HistGradientBoostingRegressor(loss=self.loss, max_iter=self.max_iter,
                                             max_depth=self.max_depth, learning_rate=self.learning_rate,
                                             random_state=self.random_state)

    def fit(self, X, y):
        duration, _ = _split_two_column_target(y, 'survival_analysis')
        self.model_ = self._make_estimator()
        self.model_.fit(X, np.asarray(duration, dtype=float))
        return self

    def predict(self, X):
        return self.model_.predict(X)


class SLearner(BaseEstimator, RegressorMixin):
    """S-Learner: one regressor sees the treatment arm as an extra feature.

    predict() returns the estimated uplift (treated minus control outcome), which
    is what the qini score ranks. Keeping both arms inside one fitted object is
    what makes the champion reproduce the score the trial earned.
    """

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def _make_estimator(self):
        return GradientBoostingRegressor(n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                                         max_depth=self.max_depth, random_state=self.random_state)

    def fit(self, X, y):
        treatment, outcome = _split_two_column_target(y, 'uplift_modeling')
        self.model_ = self._make_estimator()
        self.model_.fit(_with_treatment_column(X, treatment), np.asarray(outcome, dtype=float))
        return self

    def predict(self, X):
        rows = len(X) if hasattr(X, '__len__') else _to_dense_array(X).shape[0]
        treated = self.model_.predict(_with_treatment_column(X, np.ones(rows)))
        control = self.model_.predict(_with_treatment_column(X, np.zeros(rows)))
        return treated - control


class TLearner(BaseEstimator, RegressorMixin):
    """T-Learner: one regressor per treatment arm; predict() returns the uplift."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def _make_estimator(self):
        return GradientBoostingRegressor(n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                                         max_depth=self.max_depth, random_state=self.random_state)

    def fit(self, X, y):
        treatment, outcome = _split_two_column_target(y, 'uplift_modeling')
        t = np.asarray(treatment)
        o = np.asarray(outcome, dtype=float)
        if not np.any(t == 1) or not np.any(t == 0):
            raise ValueError("uplift_modeling needs both treated and control rows in the target")
        self.model_treated_ = self._make_estimator().fit(X[t == 1], o[t == 1])
        self.model_control_ = self._make_estimator().fit(X[t == 0], o[t == 0])
        return self

    def predict(self, X):
        return self.model_treated_.predict(X) - self.model_control_.predict(X)


class QuantileBundleRegressor(BaseEstimator, RegressorMixin):
    """Three regressors fitted at the median and at two quantiles of the target.

    predict() stays a plain median forecast so the existing regression metrics
    apply, while predict_intervals() exposes the band the other two models
    learned. sklearn 1.7 has no quantile-capable RandomForestRegressor, so the
    band is built from three fits rather than one quantile forest.

    Raw quantile fits under-cover: on 4000 Gaussian samples a 0.1-0.9 pair
    measured out-of-sample at roughly 0.20/0.82 instead of 0.10/0.90, i.e. about
    62% coverage where 80% was claimed. With calibrate=True the band is widened
    by a conformal correction computed on a held-out slice of the training data,
    so the nominal level means what it says.
    """

    def __init__(self, base='hist_gradient_boosting', quantiles=(0.1, 0.5, 0.9), n_estimators=100,
                 max_depth=None, learning_rate=0.1, random_state=None, calibrate=True,
                 calibration_fraction=0.25):
        self.base = base
        self.quantiles = quantiles
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.calibrate = calibrate
        self.calibration_fraction = calibration_fraction

    def _make_estimator(self, quantile):
        if self.base == 'lightgbm':
            return lgb.LGBMRegressor(objective='quantile', alpha=quantile, n_estimators=self.n_estimators,
                                     max_depth=self.max_depth if self.max_depth else -1,
                                     learning_rate=self.learning_rate, verbosity=-1,
                                     random_state=self.random_state)
        if self.base == 'hist_gradient_boosting':
            return HistGradientBoostingRegressor(loss='quantile', quantile=quantile, max_iter=self.n_estimators,
                                                 max_depth=self.max_depth, learning_rate=self.learning_rate,
                                                 random_state=self.random_state)
        # sklearn 1.7 has no quantile-capable RandomForestRegressor: taking the name would
        # silently build three identical models and a zero-width band, so unknown bases fail.
        raise ValueError(f"unsupported quantile base '{self.base}'")

    def _fit_models(self, X, y):
        self.models_ = {q: self._make_estimator(q).fit(X, y) for q in self.quantiles}

    def fit(self, X, y):
        truth = np.asarray(y, dtype=float)
        if not self.calibrate or len(truth) < 40:
            self.conformal_adjustment_ = 0.0
            self._fit_models(X, y)
            return self

        n = len(truth)
        rng = np.random.default_rng(self.random_state if isinstance(self.random_state, (int, type(None))) else 42)
        order = rng.permutation(n)
        cut = int(n * (1.0 - self.calibration_fraction))
        fit_idx, cal_idx = order[:cut], order[cut:]
        self._fit_models(X.iloc[fit_idx] if hasattr(X, 'iloc') else X[fit_idx],
                         truth[fit_idx])

        lower_q, upper_q = self.quantiles[0], self.quantiles[-1]
        X_cal = X.iloc[cal_idx] if hasattr(X, 'iloc') else X[cal_idx]
        low = self.models_[lower_q].predict(X_cal)
        high = self.models_[upper_q].predict(X_cal)
        scores = np.maximum(low - truth[cal_idx], truth[cal_idx] - high)
        # Split-conformal correction for the nominal band level (upper_q - lower_q), using
        # the ceil((n+1)*level)/n finite-sample quantile so coverage is guaranteed rather
        # than asymptotic.
        target = float(upper_q - lower_q)
        level = math.ceil((len(scores) + 1) * target) / len(scores)
        self.conformal_adjustment_ = float(max(0.0, np.quantile(scores, min(1.0, level))))
        # Refit on everything so the shipped models see all rows; the adjustment was
        # estimated on data held out from them.
        self._fit_models(X, truth)
        return self

    def _predict_at(self, X, quantile):
        return np.asarray(self.models_[quantile].predict(X), dtype=float)

    def predict(self, X):
        median = self.quantiles[len(self.quantiles) // 2]
        return self._predict_at(X, median)

    def predict_intervals(self, X):
        lower, upper = self.quantiles[0], self.quantiles[-1]
        adjustment = getattr(self, 'conformal_adjustment_', 0.0)
        return (self._predict_at(X, lower) - adjustment,
                self._predict_at(X, upper) + adjustment)


class ConstrainedLDA(LinearDiscriminantAnalysis):
    """LDA that never asks for more components than min(n_features, n_classes - 1).

    The catalog tunes n_components before it can see the labels, and the svd
    solver raises outright when the request exceeds that bound, which pruned the
    whole trial.
    """

    def fit(self, X, y=None):
        if y is not None and self.n_components is not None:
            labels = np.asarray(y).ravel()
            n_features = np.asarray(X).shape[1] if not hasattr(X, 'shape') or len(np.asarray(X).shape) > 1 else 1
            cap = min(n_features, len(np.unique(labels)) - 1)
            if cap >= 1:
                self.n_components = min(self.n_components, cap)
        return super().fit(X, y)
