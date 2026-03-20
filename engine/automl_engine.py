import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    VotingClassifier, VotingRegressor,
    StackingClassifier, StackingRegressor,
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, mean_squared_error, mean_absolute_error, r2_score,
)

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import catboost as cb
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False


def get_models(problem_type, n_samples, n_features, imbalance_info):
    is_classification = "classification" in problem_type
    use_balanced = imbalance_info.get("is_imbalanced", False)
    class_weight = "balanced" if use_balanced else None

    models = {}

    if is_classification:
        models["Dummy (Baseline)"] = DummyClassifier(strategy="most_frequent")
        models["Logistic Regression"] = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000, class_weight=class_weight, random_state=42, C=1.0
            )),
        ])
        models["Decision Tree"] = DecisionTreeClassifier(
            max_depth=8, class_weight=class_weight, random_state=42
        )
        models["Random Forest"] = RandomForestClassifier(
            n_estimators=150, max_depth=12, class_weight=class_weight,
            random_state=42, n_jobs=-1,
        )

        if HAS_LGBM:
            models["LightGBM"] = lgb.LGBMClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.1,
                class_weight=class_weight, random_state=42,
                verbose=-1, n_jobs=-1,
            )

        if HAS_XGB:
            scale = 1
            if use_balanced and imbalance_info.get("ratio"):
                try:
                    ratio_str = imbalance_info["ratio"].split(":")[1]
                    scale = float(ratio_str)
                except (IndexError, ValueError):
                    scale = 1
            models["XGBoost"] = xgb.XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                scale_pos_weight=scale, random_state=42,
                use_label_encoder=False, eval_metric="logloss",
                verbosity=0, n_jobs=-1,
            )

        if HAS_CATBOOST:
            models["CatBoost"] = cb.CatBoostClassifier(
                iterations=200, depth=6, learning_rate=0.1,
                auto_class_weights="Balanced" if use_balanced else None,
                random_state=42, verbose=0,
            )

        if n_samples <= 10000:
            models["SVM"] = Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(
                    kernel="rbf", class_weight=class_weight,
                    random_state=42, probability=True,
                )),
            ])
            models["KNN"] = Pipeline([
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=7, n_jobs=-1)),
            ])

        if n_samples >= 500:
            models["MLP Neural Net"] = Pipeline([
                ("scaler", StandardScaler()),
                ("model", MLPClassifier(
                    hidden_layer_sizes=(128, 64), max_iter=300,
                    random_state=42, early_stopping=True,
                )),
            ])

    else:
        models["Dummy (Baseline)"] = DummyRegressor(strategy="mean")
        models["Linear Regression"] = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=42)),
        ])
        models["Decision Tree"] = DecisionTreeRegressor(
            max_depth=8, random_state=42
        )
        models["Random Forest"] = RandomForestRegressor(
            n_estimators=150, max_depth=12, random_state=42, n_jobs=-1,
        )

        if HAS_LGBM:
            models["LightGBM"] = lgb.LGBMRegressor(
                n_estimators=200, max_depth=8, learning_rate=0.1,
                random_state=42, verbose=-1, n_jobs=-1,
            )

        if HAS_XGB:
            models["XGBoost"] = xgb.XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                random_state=42, verbosity=0, n_jobs=-1,
            )

        if HAS_CATBOOST:
            models["CatBoost"] = cb.CatBoostRegressor(
                iterations=200, depth=6, learning_rate=0.1,
                random_state=42, verbose=0,
            )

        if n_samples <= 10000:
            models["SVM"] = Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf")),
            ])

        if n_samples >= 500:
            models["MLP Neural Net"] = Pipeline([
                ("scaler", StandardScaler()),
                ("model", MLPRegressor(
                    hidden_layer_sizes=(128, 64), max_iter=300,
                    random_state=42, early_stopping=True,
                )),
            ])

    return models


def train_and_evaluate(X, y, models, problem_type):
    is_classification = "classification" in problem_type
    n_folds = 5 if len(X) > 1000 else 3

    if is_classification:
        scoring = "roc_auc" if y.nunique() == 2 else "f1_macro"
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    else:
        scoring = "neg_root_mean_squared_error"
        cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    results = []

    for name, model in models.items():
        start = time.time()
        try:
            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            train_time = round(time.time() - start, 2)

            model.fit(X, y)
            train_pred = model.predict(X)

            if is_classification:
                train_score = roc_auc_score(y, model.predict_proba(X)[:, 1]) if y.nunique() == 2 else f1_score(y, train_pred, average="macro")
            else:
                train_score = -mean_squared_error(y, train_pred, squared=False)

            cv_mean = scores.mean()
            cv_std = scores.std()
            overfit_gap = abs(train_score - cv_mean)

            results.append({
                "model": name,
                "cv_score": round(float(cv_mean), 4),
                "cv_std": round(float(cv_std), 4),
                "train_score": round(float(train_score), 4),
                "overfit_gap": round(float(overfit_gap), 4),
                "train_time": train_time,
                "scoring": scoring,
                "trained_model": model,
                "status": "success",
            })
        except Exception as e:
            results.append({
                "model": name,
                "cv_score": 0,
                "cv_std": 0,
                "train_score": 0,
                "overfit_gap": 0,
                "train_time": round(time.time() - start, 2),
                "scoring": scoring,
                "trained_model": None,
                "status": f"failed: {str(e)[:100]}",
            })

    results.sort(key=lambda x: x["cv_score"], reverse=True)
    return results


def build_ensemble(X, y, results, problem_type):
    is_classification = "classification" in problem_type
    successful = [r for r in results if r["status"] == "success" and r["trained_model"] is not None and "Dummy" not in r["model"]]

    if len(successful) < 2:
        return None, "Not enough successful models for ensemble"

    top_models = successful[:4]
    estimators = []
    for r in top_models:
        model_name = r["model"].lower().replace(" ", "_")
        estimators.append((model_name, r["trained_model"]))

    try:
        if is_classification:
            ensemble = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)
        else:
            ensemble = VotingRegressor(estimators=estimators, n_jobs=-1)

        n_folds = 5 if len(X) > 1000 else 3
        if is_classification:
            scoring = "roc_auc" if y.nunique() == 2 else "f1_macro"
            cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        else:
            scoring = "neg_root_mean_squared_error"
            cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)

        start = time.time()
        scores = cross_val_score(ensemble, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        ensemble.fit(X, y)
        train_time = round(time.time() - start, 2)

        return {
            "model": "Voting Ensemble",
            "cv_score": round(float(scores.mean()), 4),
            "cv_std": round(float(scores.std()), 4),
            "train_time": train_time,
            "components": [r["model"] for r in top_models],
            "trained_model": ensemble,
            "status": "success",
        }, None
    except Exception as e:
        return None, str(e)


def run_hpo(X, y, best_result, problem_type):
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        return None, "Optuna not installed"

    is_classification = "classification" in problem_type
    model_name = best_result["model"]

    if "LightGBM" not in model_name and "XGBoost" not in model_name and "Random Forest" not in model_name:
        return None, f"HPO not configured for {model_name}"

    def objective(trial):
        if "LightGBM" in model_name:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "verbose": -1,
                "random_state": 42,
                "n_jobs": -1,
            }
            if is_classification:
                model = lgb.LGBMClassifier(**params)
            else:
                model = lgb.LGBMRegressor(**params)

        elif "XGBoost" in model_name:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "verbosity": 0,
                "random_state": 42,
                "n_jobs": -1,
            }
            if is_classification:
                model = xgb.XGBClassifier(**params, use_label_encoder=False, eval_metric="logloss")
            else:
                model = xgb.XGBRegressor(**params)

        else:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 50, 400),
                "max_depth": trial.suggest_int("max_depth", 3, 15),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "random_state": 42,
                "n_jobs": -1,
            }
            if is_classification:
                model = RandomForestClassifier(**params)
            else:
                model = RandomForestRegressor(**params)

        n_folds = 3
        if is_classification:
            scoring = "roc_auc" if y.nunique() == 2 else "f1_macro"
            cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        else:
            scoring = "neg_root_mean_squared_error"
            cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)

        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=30, show_progress_bar=False)

    best_params = study.best_params
    best_score = study.best_value
    default_score = best_result["cv_score"]
    gain = ((best_score - default_score) / abs(default_score)) * 100 if default_score != 0 else 0

    return {
        "best_params": best_params,
        "optimized_score": round(float(best_score), 4),
        "default_score": round(float(default_score), 4),
        "gain_pct": round(float(gain), 2),
        "n_trials": 30,
        "model_name": model_name,
    }, None


def run_automl(df, target_col, problem_type, imbalance_info, progress_callback=None):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X = X.select_dtypes(include=[np.number]).fillna(0).replace([np.inf, -np.inf], 0)

    n_samples, n_features = X.shape

    regime = {
        "volume": "micro" if n_samples < 500 else "small" if n_samples < 5000 else "medium" if n_samples < 100000 else "large",
        "features": "low" if n_features < 20 else "medium" if n_features < 100 else "high",
        "n_samples": n_samples,
        "n_features": n_features,
    }

    if progress_callback:
        progress_callback("automl", 40, "Selecting models based on dataset regime...")

    models = get_models(problem_type, n_samples, n_features, imbalance_info)

    if progress_callback:
        progress_callback("automl", 50, f"Training {len(models)} models...")

    results = train_and_evaluate(X, y, models, problem_type)

    if progress_callback:
        progress_callback("automl", 65, "Building ensemble architecture...")

    ensemble_result, ensemble_error = build_ensemble(X, y, results, problem_type)

    if progress_callback:
        progress_callback("automl", 75, "Running hyperparameter optimization...")

    best_non_dummy = next((r for r in results if "Dummy" not in r["model"] and r["status"] == "success"), None)
    hpo_result = None
    if best_non_dummy:
        hpo_result, hpo_error = run_hpo(X, y, best_non_dummy, problem_type)

    leaderboard = []
    for r in results:
        entry = {k: v for k, v in r.items() if k != "trained_model"}
        leaderboard.append(entry)

    if ensemble_result:
        leaderboard.insert(0, {
            "model": ensemble_result["model"],
            "cv_score": ensemble_result["cv_score"],
            "cv_std": ensemble_result["cv_std"],
            "train_score": 0,
            "overfit_gap": 0,
            "train_time": ensemble_result["train_time"],
            "scoring": results[0]["scoring"] if results else "",
            "status": "success",
            "components": ensemble_result["components"],
        })

    all_candidates = results[:]
    if ensemble_result:
        all_candidates.insert(0, {
            "model": "Voting Ensemble",
            "cv_score": ensemble_result["cv_score"],
            "cv_std": ensemble_result["cv_std"],
            "trained_model": ensemble_result["trained_model"],
            "status": "success",
        })

    champion = max(
        [c for c in all_candidates if c["status"] == "success" and "Dummy" not in c["model"]],
        key=lambda x: x["cv_score"],
        default=None,
    )

    return {
        "regime": regime,
        "leaderboard": leaderboard,
        "ensemble": {
            "result": {k: v for k, v in ensemble_result.items() if k != "trained_model"} if ensemble_result else None,
            "error": ensemble_error,
        },
        "hpo": hpo_result,
        "champion": {
            "model": champion["model"] if champion else "N/A",
            "cv_score": champion["cv_score"] if champion else 0,
            "cv_std": champion.get("cv_std", 0) if champion else 0,
        } if champion else None,
        "champion_model_object": champion["trained_model"] if champion else None,
        "X": X,
        "y": y,
    }
