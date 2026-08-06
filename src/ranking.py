"""Stage 4b: configurable ranker interface (SPEC §2.4: logistic | hgb |
lightgbm | xgboost, default hgb), holdout evaluation, and candidate rescoring.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ID_COLS = ["user_idx", "product_id", "item_idx", "label"]


def get_feature_columns(df: pd.DataFrame, excluded: list = None) -> list:
    excluded = excluded or []
    return [c for c in df.columns if c not in ID_COLS and c not in excluded]


def split_holdout(df: pd.DataFrame, holdout_frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_fit, holdout = train_test_split(
        df, test_size=holdout_frac, random_state=seed, stratify=df["label"]
    )
    return train_fit, holdout


def available_rankers(requested: list) -> tuple[list, dict]:
    """Filter requested ranker names to those importable; return (available, skip_reasons)."""
    available = []
    skipped = {}
    for name in requested:
        if name in ("logistic", "hgb"):
            available.append(name)
        elif name == "lightgbm":
            try:
                import lightgbm  # noqa: F401
                available.append(name)
            except ImportError as e:
                skipped[name] = str(e)
        elif name == "xgboost":
            try:
                import xgboost  # noqa: F401
                available.append(name)
            except ImportError as e:
                skipped[name] = str(e)
        else:
            raise ValueError(f"unknown ranker: {name}")
    return available, skipped


class FittedRanker:
    """Wraps a fitted model (+ optional scaler) behind a uniform .score(df) API."""

    def __init__(self, name, model, scaler, feature_cols):
        self.name = name
        self.model = model
        self.scaler = scaler
        self.feature_cols = feature_cols

    def score(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].to_numpy()
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return self.model.predict_proba(X)[:, 1]

    def feature_importance(self, X_eval: pd.DataFrame = None, y_eval: np.ndarray = None, seed: int = 42) -> tuple[dict, str]:
        """Returns (importance_dict, method_label). Falls back to permutation
        importance (needs held-out X_eval/y_eval) for models like
        HistGradientBoostingClassifier that expose no native
        feature_importances_ in this sklearn version."""
        if hasattr(self.model, "feature_importances_"):
            return dict(zip(self.feature_cols, self.model.feature_importances_.tolist())), "native feature_importances_"
        if hasattr(self.model, "coef_"):
            return dict(zip(self.feature_cols, np.abs(self.model.coef_[0]).tolist())), "|standardized coef|"
        if X_eval is not None and y_eval is not None:
            X = X_eval[self.feature_cols].to_numpy()
            if self.scaler is not None:
                X = self.scaler.transform(X)
            result = permutation_importance(
                self.model, X, y_eval, n_repeats=10, random_state=seed, scoring="roc_auc"
            )
            return dict(zip(self.feature_cols, result.importances_mean.tolist())), "permutation importance (delta AUC)"
        return {}, "unavailable"


def fit_ranker(name: str, train_df: pd.DataFrame, feature_cols: list, config: dict, seed: int) -> FittedRanker:
    X = train_df[feature_cols].to_numpy()
    y = train_df["label"].to_numpy()
    scaler = None

    if name == "logistic":
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        params = config["ranking"]["logistic"]
        model = LogisticRegression(max_iter=params["max_iter"], C=params["C"], random_state=seed)
        model.fit(X, y)
    elif name == "hgb":
        params = config["ranking"]["hgb"]
        model = HistGradientBoostingClassifier(max_iter=params["max_iter"], random_state=seed)
        model.fit(X, y)
    elif name == "lightgbm":
        import lightgbm as lgb
        params = config["ranking"]["lightgbm"]
        model = lgb.LGBMClassifier(n_estimators=params["n_estimators"], random_state=seed, verbosity=-1)
        model.fit(X, y)
    elif name == "xgboost":
        import xgboost as xgb
        params = config["ranking"]["xgboost"]
        model = xgb.XGBClassifier(n_estimators=params["n_estimators"], random_state=seed, eval_metric="logloss")
        model.fit(X, y)
    else:
        raise ValueError(f"unknown ranker: {name}")

    return FittedRanker(name, model, scaler, feature_cols)


def evaluate_auc(ranker: FittedRanker, holdout_df: pd.DataFrame) -> dict:
    y_true = holdout_df["label"].to_numpy()
    y_score = ranker.score(holdout_df)
    return {
        "auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "n_holdout": len(holdout_df),
        "n_pos_holdout": int(y_true.sum()),
    }


def evaluate_auc_raw_itemcf_score(holdout_df: pd.DataFrame) -> dict:
    """No-model baseline: use the raw itemcf_score column directly as the
    ranking score (no training), for a like-for-like comparison."""
    y_true = holdout_df["label"].to_numpy()
    y_score = holdout_df["itemcf_score"].to_numpy()
    return {
        "auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "n_holdout": len(holdout_df),
        "n_pos_holdout": int(y_true.sum()),
    }
