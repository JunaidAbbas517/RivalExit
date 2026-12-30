"""Training of the tree ensembles (Section 4.2). The engine never changes a trained model."""
import numpy as np

from .data import SETTINGS

MODELS = ("lightgbm", "xgboost", "small_lightgbm", "small_xgboost", "random_forest")


def model_parameters(dataset, model, task, seed):
    """Selected hyperparameters of the paper."""
    params = dict(SETTINGS["models"][dataset][model])
    if isinstance(params["n_estimators"], dict):   # small models have a number per task and seed
        params["n_estimators"] = params["n_estimators"][task][str(seed)]
    return params


def train_model(name, params, X, y, seed):
    """Train one model. The classes in y must be 0, 1, 2, ... without gaps.

    The second half of the columns of X are the missing flags.
    """
    params = dict(params)
    noise = params.pop("jitter_sigma", 0.0)
    power = params.pop("class_weight_power", 0.0)
    X, y = add_noise(X, y, noise, seed)
    weight = class_weights(y, power)[y]

    if name.endswith("lightgbm"):
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(**params, n_jobs=1, random_state=seed, verbose=-1)
    elif name.endswith("xgboost"):
        from xgboost import XGBClassifier
        model = XGBClassifier(**params, tree_method="hist", n_jobs=1, random_state=seed)
    elif name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(**params, n_jobs=1, random_state=seed)
    else:
        raise ValueError(f"model must be one of {MODELS}")
    return model.fit(X, y, sample_weight=weight)


def add_noise(X, y, sigma, seed):
    """Add a copy of the training data with Gaussian noise on the features."""
    if sigma <= 0:
        return X, y
    n_features = X.shape[1] // 2
    copy = X.copy()
    noise = np.random.default_rng(seed + 888).normal(0.0, sigma, size=(len(X), n_features))
    copy[:, :n_features] += noise.astype(np.float32)
    return np.vstack([X, copy]), np.concatenate([y, y])


def class_weights(y, power):
    """Higher weights for rare classes. A power of 0 gives equal weights."""
    count = np.bincount(y).astype(np.float64)
    if power <= 0:
        return np.ones(len(count), dtype=np.float32)
    weight = np.clip((count.sum() / (len(count) * count)) ** power, 0.5, 10.0)
    return (weight / weight.mean()).astype(np.float32)
