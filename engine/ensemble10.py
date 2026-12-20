"""Ten diverse engines with cross-engine amplification and Viterbi decoding.

Nine tabular engines share the same stacked rows (visual/temporal features plus
the neural probability stream).  The tenth engine is the custom
ScreenNet + TemporalFlowNet vision net.  Their per-second probabilities are
cross-amplified into consensus meta-features and combined by a level-2
meta-amplifier that is trained strictly out-of-fold.
"""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler
from torch import nn

from engine.temporal_net import ResidualDilatedBlock

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None
    HAS_XGBOOST = False

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except Exception:  # pragma: no cover - optional dependency
    CatBoostClassifier = None
    HAS_CATBOOST = False

TABULAR_ENGINE_NAMES = [
    "lgbm",
    "lgbm_dart",
    "xgboost",
    "catboost",
    "histgb",
    "extratrees",
    "randomforest",
    "restabnet",
    "linear",
]
VISION_ENGINE = "vision"
ENGINE_NAMES = TABULAR_ENGINE_NAMES + [VISION_ENGINE]
CONSENSUS_COLS = [
    "consensus",
    "engine_median",
    "engine_std",
    "engine_spread",
    "top3_mean",
    "vote_share",
    "consensus_roll3",
    "consensus_roll11",
    "vision",
    "vision_roll3",
    "vision_roll11",
]


def scaled_input_pipeline():
    """Robust scaling then a normal quantile transform, fitted per fold."""
    return Pipeline(
        [
            ("robust", RobustScaler(quantile_range=(5.0, 95.0))),
            (
                "quantile",
                QuantileTransformer(
                    n_quantiles=1000,
                    output_distribution="normal",
                    subsample=50000,
                    random_state=0,
                ),
            ),
        ]
    )


class CalibratedLinearEngine:
    """Robust + quantile scaling with an inner sweep over the L2 strength."""

    def __init__(self, c_values=(0.05, 0.2, 1.0), seed=42):
        self.c_values = tuple(c_values)
        self.seed = seed
        self.scaler = None
        self.model = None
        self.best_c = None

    def fit(self, rows, labels):
        rows = np.asarray(rows, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int32)
        rng = np.random.RandomState(self.seed)
        order = rng.permutation(rows.shape[0])
        cut = int(rows.shape[0] * 0.8)
        train_rows = rows[order[:cut]]
        holdout_rows = rows[order[cut:]]
        train_labels = labels[order[:cut]]
        holdout_labels = labels[order[cut:]]
        self.scaler = scaled_input_pipeline()
        train_scaled = self.scaler.fit_transform(train_rows)
        holdout_scaled = self.scaler.transform(holdout_rows)
        best_c = self.c_values[0]
        best_loss = None
        for value in self.c_values:
            candidate = LogisticRegression(
                alpha=1.0 / value,
                class_weight="balanced",
                max_iter=1000,
                solver="lbfgs",
            )
            candidate.fit(train_scaled, train_labels)
            loss = float(
                log_loss(
                    holdout_labels,
                    candidate.predict_proba(holdout_scaled)[:, 1],
                    labels=[0, 1],
                )
            )
            if best_loss is None or loss < best_loss:
                best_loss = loss
                best_c = value
        self.best_c = float(best_c)
        self.model = LogisticRegression(
            alpha=1.0 / self.best_c,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
        )
        self.model.fit(self.scaler.transform(rows), labels)
        return self

    def predict_proba(self, rows):
        scaled = self.scaler.transform(np.asarray(rows, dtype=np.float32))
        return self.model.predict_proba(scaled)


class VisionSequenceEngine(nn.Module):
    """Dilated temporal net with a BiGRU over visual embedding windows."""

    def __init__(self, embed_dim=24, scalar_dim=64, temporal_dim=4, hidden=128):
        super().__init__()
        input_dim = embed_dim + scalar_dim + temporal_dim
        self.input_projection = nn.Conv1d(input_dim, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                ResidualDilatedBlock(hidden, dilation)
                for dilation in (1, 2, 4, 8, 16)
            ]
        )
        self.gru = nn.GRU(
            hidden, hidden // 2, batch_first=True, bidirectional=True
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, embeddings, scalars, temporal, mask=None):
        features = torch.cat([embeddings, scalars, temporal], dim=-1)
        sequence = features.transpose(1, 2)
        sequence = self.input_projection(sequence)
        for block in self.blocks:
            sequence = block(sequence)
        sequence = sequence.transpose(1, 2)
        sequence, _ = self.gru(sequence)
        return self.head(self.norm(sequence)).squeeze(-1)


class _ResidualBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, inputs):
        return inputs + self.block(inputs)


class ResTabNet(nn.Module):
    """Residual tabular MLP with LayerNorm, SiLU and dropout."""

    def __init__(self, input_dim, hidden_dim=128, dropout=0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _ResidualBlock(hidden_dim, dropout),
            _ResidualBlock(hidden_dim, dropout),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, inputs):
        return self.head(self.blocks(self.stem(inputs))).squeeze(-1)


class ResTabNetClassifier:
    """Small sklearn-style wrapper so slot 8 fits the shared bank."""

    def __init__(self, epochs=14, hidden_dim=128, batch_size=4096, lr=2e-3,
                 seed=42, threads=4, dropout=0.25):
        self.epochs = epochs
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.threads = threads
        self.dropout = dropout
        self.scaler = None
        self.model = None

    def fit(self, rows, labels):
        torch.set_num_threads(max(1, int(self.threads)))
        torch.manual_seed(self.seed)
        rows = np.asarray(rows, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.float32)
        self.scaler = scaled_input_pipeline()
        normalised = self.scaler.fit_transform(rows).astype(np.float32)
        self.model = ResTabNet(
            normalised.shape[1], hidden_dim=self.hidden_dim, dropout=self.dropout
        )
        optimiser = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=1e-4
        )
        total = max(self.epochs, 1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=total
        )
        positives = float(labels.sum())
        negatives = float(labels.shape[0] - positives)
        weight_pos = negatives / max(positives, 1.0)
        inputs = torch.from_numpy(normalised)
        targets = torch.from_numpy(labels)
        generator = torch.Generator().manual_seed(self.seed)
        self.model.train()
        for _ in range(total):
            order = torch.randperm(inputs.shape[0], generator=generator)
            for start in range(0, inputs.shape[0], self.batch_size):
                index = order[start:start + self.batch_size]
                optimiser.zero_grad()
                logits = self.model(inputs[index])
                target = targets[index]
                weight = 1.0 + (weight_pos - 1.0) * target
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, target, weight=weight, reduction="mean"
                )
                loss.backward()
                optimiser.step()
            scheduler.step()
        self.model.eval()
        return self

    def predict_proba(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        normalised = self.scaler.transform(rows).astype(np.float32)
        outputs = np.zeros(normalised.shape[0], dtype=np.float32)
        with torch.no_grad():
            for start in range(0, normalised.shape[0], 8192):
                chunk = torch.from_numpy(normalised[start:start + 8192])
                logits = self.model(chunk)
                outputs[start:start + 8192] = (
                    torch.sigmoid(logits).numpy().astype(np.float32)
                )
        return np.stack([1.0 - outputs, outputs], axis=1)


def make_engines(seed=42, threads=6):
    """Build the nine tabular engines in a fixed order."""
    engines = {}
    engines["lgbm"] = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=8,
        min_child_samples=60,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=seed,
        n_jobs=threads,
        verbosity=-1,
    )
    engines["lgbm_dart"] = lgb.LGBMClassifier(
        boosting_type="dart",
        drop_rate=0.1,
        objective="binary",
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=12,
        min_child_samples=60,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=seed,
        n_jobs=threads,
        verbosity=-1,
    )
    if HAS_XGBOOST:
        engines["xgboost"] = XGBClassifier(
            max_depth=4,
            n_estimators=300,
            learning_rate=0.05,
            colsample_bytree=0.7,
            subsample=0.8,
            reg_lambda=2.0,
            min_child_weight=20.0,
            tree_method="hist",
            random_state=seed,
            n_jobs=threads,
            eval_metric="logloss",
        )
    else:
        engines["xgboost"] = HistGradientBoostingClassifier(
            max_leaf_nodes=10,
            learning_rate=0.07,
            max_iter=260,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=seed + 1,
        )
    if HAS_CATBOOST:
        engines["catboost"] = CatBoostClassifier(
            iterations=300,
            depth=5,
            learning_rate=0.06,
            l2_leaf_reg=4.0,
            loss_function="Logloss",
            random_seed=seed,
            verbose=False,
            thread_count=threads,
            auto_class_weights="Balanced",
            allow_writing_files=False,
        )
    else:
        engines["catboost"] = HistGradientBoostingClassifier(
            max_leaf_nodes=20,
            learning_rate=0.05,
            max_iter=300,
            l2_regularization=4.0,
            class_weight="balanced",
            random_state=seed + 2,
        )
    engines["histgb"] = HistGradientBoostingClassifier(
        max_leaf_nodes=15,
        learning_rate=0.06,
        max_iter=250,
        l2_regularization=2.0,
        class_weight="balanced",
        early_stopping=False,
        random_state=seed,
    )
    engines["extratrees"] = ExtraTreesClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=20,
        max_features="sqrt",
        class_weight="balanced",
        random_state=seed,
        n_jobs=threads,
    )
    engines["randomforest"] = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_leaf=25,
        max_features="sqrt",
        class_weight="balanced",
        random_state=seed,
        n_jobs=threads,
    )
    engines["restabnet"] = ResTabNetClassifier(
        threads=min(threads, 4), seed=seed
    )
    engines["linear"] = CalibratedLinearEngine(seed=seed)
    return engines


class EngineBank:
    """Fits and scores the nine tabular engines as one aligned unit."""

    def __init__(self, seed=42, threads=6, verbose=True):
        self.seed = seed
        self.threads = threads
        self.verbose = verbose
        self.engines = make_engines(seed=seed, threads=threads)
        self.names = list(TABULAR_ENGINE_NAMES)
        self.train_seconds = {}

    def fit(self, rows, labels):
        rows = np.asarray(rows, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int32)
        positives = max(int(labels.sum()), 1)
        negatives = max(int(labels.shape[0] - positives), 1)
        for name in self.names:
            started = time.time()
            model = self.engines[name]
            if name == "xgboost" and HAS_XGBOOST:
                model.set_params(scale_pos_weight=float(negatives) / positives)
            model.fit(rows, labels)
            self.train_seconds[name] = time.time() - started
            if self.verbose:
                print(
                    "    %-13s %5.1f s"
                    % (name, self.train_seconds[name]),
                    flush=True,
                )
        return self

    def predict(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        columns = []
        for name in self.names:
            probability = self.engines[name].predict_proba(rows)[:, 1]
            columns.append(np.asarray(probability, dtype=np.float32))
        return np.stack(columns, axis=1).astype(np.float32)

    def feature_importance_names(self):
        return [name for name in self.names]


def rolling_mean(values, window):
    series = pd.Series(np.asarray(values, dtype=np.float64))
    return series.rolling(window, center=True, min_periods=1).mean().to_numpy()


def rolling_within(values, window, offsets):
    """Centred rolling mean that never crosses a video boundary."""
    values = np.asarray(values, dtype=np.float64)
    result = np.zeros(values.shape[0], dtype=np.float64)
    for index in range(len(offsets) - 1):
        start = int(offsets[index])
        stop = int(offsets[index + 1])
        if stop > start:
            result[start:stop] = rolling_mean(values[start:stop], window)
    return result


def video_rank(values, offsets):
    """Percentile rank inside each video, so scale differences cannot bias."""
    values = np.asarray(values, dtype=np.float64)
    result = np.zeros(values.shape[0], dtype=np.float64)
    for index in range(len(offsets) - 1):
        start = int(offsets[index])
        stop = int(offsets[index + 1])
        count = stop - start
        if count <= 0:
            continue
        order = np.argsort(values[start:stop], kind="stable")
        ranks = np.empty(count, dtype=np.float64)
        ranks[order] = np.arange(count, dtype=np.float64)
        result[start:stop] = ranks / max(count - 1.0, 1.0)
    return result


def engine_weights(probabilities, labels):
    """Weight engines by their out-of-fold ranking skill."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    weights = []
    for column in range(probabilities.shape[1]):
        try:
            auc = float(roc_auc_score(labels, probabilities[:, column]))
        except ValueError:
            auc = 0.5
        weights.append(max(auc - 0.5, 0.01))
    total = float(sum(weights))
    return np.asarray([value / total for value in weights], dtype=np.float64)


def consensus_features(probabilities, vision, weights, offsets):
    """Cross-engine amplification: what the ten engines agree and disagree on."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    vision = np.asarray(vision, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64)
    consensus = probabilities @ weights
    ordered = np.sort(probabilities, axis=1)
    top3 = ordered[:, -min(3, ordered.shape[1]):].mean(axis=1)
    return np.stack(
        [
            consensus,
            np.median(probabilities, axis=1),
            probabilities.std(axis=1),
            ordered[:, -1] - ordered[:, 0],
            top3,
            (probabilities >= 0.5).mean(axis=1),
            rolling_within(consensus, 3, offsets),
            rolling_within(consensus, 11, offsets),
            vision,
            rolling_within(vision, 3, offsets),
            rolling_within(vision, 11, offsets),
        ],
        axis=1,
    )


def meta_matrix(probabilities, vision, weights, offsets, ranks=True):
    probabilities = np.asarray(probabilities, dtype=np.float32)
    extra = consensus_features(probabilities, vision, weights, offsets)
    blocks = [probabilities, extra.astype(np.float32)]
    if ranks:
        ranked = [
            video_rank(probabilities[:, column], offsets)
            for column in range(probabilities.shape[1])
        ]
        ranked.append(video_rank(np.asarray(vision, dtype=np.float64).reshape(-1), offsets))
        ranked.append(video_rank(extra[:, 0], offsets))
        blocks.append(np.stack(ranked, axis=1).astype(np.float32))
    return np.concatenate(blocks, axis=1).astype(np.float32)


class MetaAmplifier:
    """Regularised level-2 blend of a linear and a shallow boosted model."""

    def __init__(self, seed=42, threads=6, blend=0.15, estimators=700,
                 leaves=63, min_child_samples=40, learning_rate=0.05,
                 reg_lambda=1.0):
        self.seed = seed
        self.threads = threads
        self.blend = blend
        self.linear = Pipeline(
            [
                ("scale", scaled_input_pipeline()),
                (
                    "logistic",
                    LogisticRegression(
                        alpha=1.4,
                        class_weight="balanced",
                        max_iter=1000,
                        solver="lbfgs",
                    ),
                ),
            ]
        )
        self.booster = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=estimators,
            learning_rate=learning_rate,
            num_leaves=leaves,
            min_child_samples=min_child_samples,
            colsample_bytree=0.9,
            subsample=0.9,
            subsample_freq=1,
            reg_lambda=reg_lambda,
            class_weight="balanced",
            random_state=seed,
            n_jobs=threads,
            verbosity=-1,
        )

    def fit(self, rows, labels):
        rows = np.asarray(rows, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int32)
        self.linear.fit(rows, labels)
        self.booster.fit(rows, labels)
        return self

    def predict_proba(self, rows):
        rows = np.asarray(rows, dtype=np.float32)
        linear = self.linear.predict_proba(rows)[:, 1]
        boosted = self.booster.predict_proba(rows)[:, 1]
        mixed = self.blend * linear + (1.0 - self.blend) * boosted
        mixed = np.clip(mixed, 1e-6, 1.0 - 1e-6)
        return np.stack([1.0 - mixed, mixed], axis=1)


def engine_report(probabilities, labels, names=None):
    """Per-engine AUC and mean probability as a small table."""
    names = names or TABULAR_ENGINE_NAMES
    report = []
    for column, name in enumerate(names):
        try:
            auc = float(roc_auc_score(labels, probabilities[:, column]))
        except ValueError:
            auc = 0.5
        report.append(
            {
                "engine": name,
                "auc": auc,
                "mean_probability": float(probabilities[:, column].mean()),
            }
        )
    return report
