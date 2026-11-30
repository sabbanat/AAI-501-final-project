"""Supervised Shot Classification & Clutch Shooter Rankings.

Trains and compares three supervised classifiers on chronological NBA Q4/OT splits
(2024 Train -> 2025 Validation -> 2026 Held-Out Test + 2027 Live):
  1. Logistic Regression (foundational linear baseline + feature coefficients)
  2. K-Nearest Neighbors (distance-weighted KNN tuned over k on 2025 Validation)
  3. TensorFlow/Keras Functional API Neural Network (BatchNorm + Dropout + EarlyStopping)

Exports model comparison metrics, KNN tuning logs, fourth-quarter & strict clutch
player efficiency leaderboards (FG% Over Expected & Points Over Expected),
per-cluster expected points per shot (for PuLP optimization later), and a
3-panel diagnostic figure (Heatmap, Epoch Convergence, and Test ROC Curves).
"""

import os
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tensorflow import keras
from tensorflow.keras import layers


SEED = 42
KNN_GRID = [15, 31, 51, 75, 101, 151]
MIN_Q4_FGA = 150
MIN_CLUTCH_FGA = 45

NUM_FEATURES = [
    "coord_radius_ft",
    "shot_angle_deg",
    "x_legacy",
    "y_legacy",
    "sec_remaining",
    "pre_shot_score_diff",
    "is_home",
    "is_ot",
    "in_paint_rect",
    "player_prior_fg_pct",
    "player_zone_prior_fg_pct",
    "in_game_prior_fga",
    "in_game_prior_fg_pct",
]

CAT_FEATURES = [
    "basic_zone",
    "shot_mechanic",
    "player_cluster",
    "season_type_id",
]


def locate_modeling_dir() -> Path:
    """Locate data/modeling/ containing the clustered Q4 CSV splits: find data/modeling folder containing Q4 CSV splits"""
    repo_root = Path(__file__).resolve().parents[1]
    for folder in [repo_root / "data" / "modeling", Path.cwd() / "modeling_data", Path.cwd()]:
        if (folder / "q4_shots_train_2024.csv").exists():
            return folder
    raise FileNotFoundError(
        "Could not find q4_shots_train_2024.csv. Run preprocess_data.py and kmeans_clustering.py first."
    )


def load_splits(modeling_dir: Path) -> dict[str, pd.DataFrame]:
    """Load chronological Q4/OT train, validation, test, and live splits."""
    files = {
        "train": "q4_shots_train_2024.csv",
        "val": "q4_shots_val_2025.csv",
        "test": "q4_shots_test_2026.csv",
        "live": "q4_shots_live_2027.csv",
    }
    splits = {}
    for key, fname in files.items():
        fpath = modeling_dir / fname
        if fpath.exists():
            df = pd.read_csv(fpath, low_memory=False)
            if "player_cluster" not in df.columns:
                raise ValueError(f"{fname} is missing 'player_cluster'. Run kmeans_clustering.py first.")
            splits[key] = df
    return splits


def build_feature_matrices(splits: dict[str, pd.DataFrame]):
    """Scales numeric features and one-hot encodes categories using only 2024 Train so test data never leaks."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )
    all_cols = NUM_FEATURES + CAT_FEATURES

    X_train = preprocessor.fit_transform(splits["train"][all_cols]).astype(np.float32)
    y_train = splits["train"]["shot_made"].values.astype(np.float32)

    X_val = preprocessor.transform(splits["val"][all_cols]).astype(np.float32)
    y_val = splits["val"]["shot_made"].values.astype(np.float32)

    X_test = preprocessor.transform(splits["test"][all_cols]).astype(np.float32)
    y_test = splits["test"]["shot_made"].values.astype(np.float32)

    X_live, y_live = None, None
    if "live" in splits:
        X_live = preprocessor.transform(splits["live"][all_cols]).astype(np.float32)
        y_live = splits["live"]["shot_made"].values.astype(np.float32)

    feature_names = list(preprocessor.get_feature_names_out())
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), (X_live, y_live), feature_names


def tune_knn_classifier(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
) -> tuple[KNeighborsClassifier, int, pd.DataFrame]:
    """Tune distance-weighted KNN over k on the 2025 Validation set: tests k belongs {15, 31, 51, 75, 101, 151} on 2025 validation and keeps the k with the highest ROC-AUC"""
    rows = []
    best_k = KNN_GRID[0]
    best_auc = -1.0
    best_model = None

    for k in KNN_GRID:
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1)
        knn.fit(X_train, y_train)
        val_prob = knn.predict_proba(X_val)[:, 1]
        val_auc = float(roc_auc_score(y_val, val_prob))
        val_acc = float(accuracy_score(y_val, (val_prob >= 0.5).astype(int)))
        rows.append({"k": k, "val_accuracy": round(val_acc, 4), "val_roc_auc": round(val_auc, 4)})
        print(f"  KNN k={k:>3}: Val Accuracy={val_acc:.4f}, Val ROC-AUC={val_auc:.4f}")
        if val_auc > best_auc:
            best_auc = val_auc
            best_k = k
            best_model = knn

    return best_model, best_k, pd.DataFrame(rows)


def build_and_train_keras_nn(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
) -> tuple[keras.Model, keras.callbacks.History]:
    """Build and train a Functional API Neural Network with BatchNorm, Dropout & EarlyStopping."""
    tf.random.set_seed(SEED)
    inputs = keras.Input(shape=(X_train.shape[1],), name="shot_features")
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="make_probability")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Clutch_Shot_Keras_NN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="roc_auc")],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_roc_auc", mode="max", patience=4, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_roc_auc", mode="max", factor=0.5, patience=2, min_lr=1e-5
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=256,
        callbacks=callbacks,
        verbose=1,
    )
    return model, history


def score_predictions(y_true: np.ndarray, y_prob: np.ndarray, model_name: str, subset: str) -> dict:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix counts."""
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "subset": subset,
        "model": model_name,
        "n_shots": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "tp": int(tp),
        "fp_type1": int(fp),
        "fn_type2": int(fn),
        "tn": int(tn),
    }


def rank_clutch_shooters(df_eval: pd.DataFrame, probs: np.ndarray, min_fga: int) -> pd.DataFrame:
    """Rank players by FG% Over Expected (Actual FG% - Keras Expected xFG%) and total Points Over Expected."""
    sub = df_eval.copy()
    sub["xFG"] = probs
    sub["actual_pts"] = sub["shot_made"] * sub["shot_value"]
    sub["expected_pts"] = sub["xFG"] * sub["shot_value"]
    sub["poe"] = sub["actual_pts"] - sub["expected_pts"]

    leaders = sub.groupby("person_id", as_index=False).agg(
        player_name=("player_name", "last"),
        team_tricode=("team_tricode", "last"),
        player_cluster=("player_cluster", "last"),
        player_archetype=("player_archetype", "last"),
        fga=("shot_made", "count"),
        fgm=("shot_made", "sum"),
        actual_fg_pct=("shot_made", "mean"),
        expected_fg_pct=("xFG", "mean"),
        actual_pps=("actual_pts", "mean"),
        expected_pps=("expected_pts", "mean"),
        total_points_over_expected=("poe", "sum"),
    )
    leaders["fg_pct_over_expected"] = leaders["actual_fg_pct"] - leaders["expected_fg_pct"]
    qualified = leaders[leaders["fga"] >= min_fga].sort_values("fg_pct_over_expected", ascending=False)
    return qualified.round(4)


def save_evaluation_plots(
    train_df: pd.DataFrame,
    history: keras.callbacks.History,
    y_test: np.ndarray,
    clutch_mask: np.ndarray,
    lr_prob: np.ndarray,
    knn_prob: np.ndarray,
    nn_prob: np.ndarray,
    best_k: int,
    fig_dir: Path,
) -> None:
    """Generate 3-panel plot: Feature Heatmap, Keras Epoch Curves, and 2026 Test ROC Curves."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6))

    # Panel A: Continuous Feature Correlation Heatmap 
    heat_cols = [
        "coord_radius_ft",
        "shot_angle_deg",
        "sec_remaining",
        "pre_shot_score_diff",
        "player_prior_fg_pct",
        "player_zone_prior_fg_pct",
        "in_game_prior_fga",
    ]
    labels = ["Radius (ft)", "Angle (deg)", "Sec Left", "Score Diff", "Career FG%", "Zone FG%", "In-Game FGA"]
    corr = train_df[heat_cols].corr()
    corr.index, corr.columns = labels, labels
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1.0, vmax=1.0,
        cbar=False, square=True, annot_kws={"size": 8.5}, ax=axes[0]
    )
    axes[0].set_title("A. Continuous Feature Correlation (2024 Train)", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].tick_params(axis="y", rotation=0)

    # Panel B: Keras Training & Validation Convergence 
    ep = range(1, len(history.history["loss"]) + 1)
    ax_b = axes[1]
    l1 = ax_b.plot(ep, history.history["loss"], marker="o", markersize=4, color="#1f77b4", label="Train Loss")
    l2 = ax_b.plot(ep, history.history["val_loss"], marker="s", markersize=4, linestyle="--", color="#1f77b4", alpha=0.75, label="Val Loss (2025)")
    ax_b.set_xlabel("Epoch")
    ax_b.set_ylabel("Binary Cross-Entropy Loss", color="#1f77b4")
    ax_b.tick_params(axis="y", labelcolor="#1f77b4")

    ax_b2 = ax_b.twinx()
    l3 = ax_b2.plot(ep, history.history["roc_auc"], marker="^", markersize=4, color="#d62728", label="Train ROC-AUC")
    l4 = ax_b2.plot(ep, history.history["val_roc_auc"], marker="d", markersize=4, linestyle="--", color="#2ca02c", label="Val ROC-AUC (2025)")
    ax_b2.set_ylabel("ROC-AUC", color="#2ca02c")
    ax_b2.tick_params(axis="y", labelcolor="#2ca02c")
    ax_b2.grid(False)

    lines = l1 + l2 + l3 + l4
    ax_b.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5, frameon=True)
    ax_b.set_title("B. Keras Neural Network Convergence", fontweight="bold")

    # Panel C: Overlaid ROC-AUC Curves on 2026 Held-Out Test Set 
    ax_c = axes[2]
    for label, prob, color, ls in [
        (f"Keras NN (Q4 AUC = {roc_auc_score(y_test, nn_prob):.3f})", nn_prob, "#d62728", "-"),
        (f"Logistic Reg (Q4 AUC = {roc_auc_score(y_test, lr_prob):.3f})", lr_prob, "#1f77b4", "--"),
        (f"KNN k={best_k} (Q4 AUC = {roc_auc_score(y_test, knn_prob):.3f})", knn_prob, "#ff7f0e", "-."),
    ]:
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax_c.plot(fpr, tpr, linewidth=2.2, linestyle=ls, color=color, label=label)

    fpr_cl, tpr_cl, _ = roc_curve(y_test[clutch_mask], nn_prob[clutch_mask])
    cl_auc = roc_auc_score(y_test[clutch_mask], nn_prob[clutch_mask])
    ax_c.plot(fpr_cl, tpr_cl, linewidth=2.2, linestyle=":", color="#2ca02c", label=f"Keras NN (Clutch AUC = {cl_auc:.3f})")
    ax_c.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random Classifier (0.500)")
    ax_c.set_xlabel("False Positive Rate (Type I Error)")
    ax_c.set_ylabel("True Positive Rate (Recall)")
    ax_c.set_title("C. 2026 Held-Out Test ROC Curves", fontweight="bold")
    ax_c.legend(loc="lower right", fontsize=8.3, frameon=True)

    plt.tight_layout()
    out_fig = fig_dir / "supervised_evaluation.png"
    plt.savefig(out_fig, dpi=150)
    plt.close(fig)
    print(f"Saved evaluation figure: {out_fig}")


def main():
    np.random.seed(SEED)
    modeling_dir = locate_modeling_dir()
    splits = load_splits(modeling_dir)
    (X_train, y_train), (X_val, y_val), (X_test, y_test), (X_live, y_live), feat_names = build_feature_matrices(splits)

    print(f"Loaded splits -> Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # 1. Logistic Regression Baseline
    print("\n1. Training Logistic Regression Baseline...")
    lr_model = LogisticRegression(max_iter=1000, random_state=SEED)
    lr_model.fit(X_train, y_train)
    lr_test_prob = lr_model.predict_proba(X_test)[:, 1]

    coef_df = pd.DataFrame({"feature": feat_names, "coefficient": lr_model.coef_[0]}).sort_values(
        "coefficient", ascending=False
    )
    coef_df.to_csv(modeling_dir / "logistic_regression_coefficients.csv", index=False)

    # 2. Distance-Weighted KNN Classifier (tuned on 2025 Validation)
    print("\n2. Tuning KNN Classifier on 2025 Validation Set...")
    knn_model, best_k, knn_grid_df = tune_knn_classifier(X_train, y_train, X_val, y_val)
    knn_grid_df.to_csv(modeling_dir / "knn_validation_tuning.csv", index=False)
    knn_test_prob = knn_model.predict_proba(X_test)[:, 1]

    # 3. TensorFlow/Keras Functional API Neural Network
    print("\n3. Training TensorFlow/Keras Neural Network...")
    nn_model, history = build_and_train_keras_nn(X_train, y_train, X_val, y_val)
    nn_test_prob = nn_model.predict(X_test, batch_size=1024, verbose=0).ravel()

    # 4. Evaluate All Models on 2026 Held-Out Test Set (Full Q4/OT & Strict Clutch)
    test_df = splits["test"]
    clutch_mask = test_df["is_clutch"].values == 1
    results = [
        score_predictions(y_test, lr_test_prob, "Logistic Regression (Baseline)", "2026_Full_Q4_OT"),
        score_predictions(y_test, knn_test_prob, f"KNN (k={best_k})", "2026_Full_Q4_OT"),
        score_predictions(y_test, nn_test_prob, "Keras Neural Network", "2026_Full_Q4_OT"),
        score_predictions(y_test[clutch_mask], lr_test_prob[clutch_mask], "Logistic Regression (Baseline)", "2026_Strict_Clutch"),
        score_predictions(y_test[clutch_mask], knn_test_prob[clutch_mask], f"KNN (k={best_k})", "2026_Strict_Clutch"),
        score_predictions(y_test[clutch_mask], nn_test_prob[clutch_mask], "Keras Neural Network", "2026_Strict_Clutch"),
    ]
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(modeling_dir / "supervised_model_comparison_2026.csv", index=False)
    print("\n--- 2026 Held-Out Test Comparison ---")
    print(metrics_df.to_string(index=False))

    # 5. Rank 2026 Fourth-Quarter & Strict Clutch Shooters via Keras xFG%
    q4_board = rank_clutch_shooters(test_df, nn_test_prob, min_fga=MIN_Q4_FGA)
    q4_board.to_csv(modeling_dir / "leaderboard_2026_q4_shooters.csv", index=False)

    clutch_board = rank_clutch_shooters(
        test_df[clutch_mask], nn_test_prob[clutch_mask], min_fga=MIN_CLUTCH_FGA
    )
    clutch_board.to_csv(modeling_dir / "leaderboard_2026_strict_clutch.csv", index=False)
    print("\n--- Top 10 Strict Clutch Shooters in 2026 (FG% Over Expected) ---")
    print(
        clutch_board[
            ["player_name", "team_tricode", "player_archetype", "fga", "actual_fg_pct", "expected_fg_pct", "fg_pct_over_expected", "total_points_over_expected"]
        ].head(10).to_string(index=False)
    )

    # Export Keras Expected Points Per Shot per K-Means Cluster (for PuLP optimization)
    cl_sub = test_df[clutch_mask].copy()
    cl_sub["x_pts"] = nn_test_prob[clutch_mask] * cl_sub["shot_value"]
    cl_sub["act_pts"] = cl_sub["shot_made"] * cl_sub["shot_value"]
    cluster_pps = cl_sub.groupby(["player_cluster", "player_archetype"], as_index=False).agg(
        clutch_shots=("shot_made", "count"),
        actual_clutch_pps=("act_pts", "mean"),
        keras_expected_pps=("x_pts", "mean"),
    )
    cluster_pps["historical_shot_share"] = (cluster_pps["clutch_shots"] / cluster_pps["clutch_shots"].sum()).round(4)
    cluster_pps.round(4).to_csv(modeling_dir / "keras_cluster_expected_pps.csv", index=False)

    # Score Live 2027 Early-Season Clutch Snapshot
    if X_live is not None and "live" in splits:
        nn_live_prob = nn_model.predict(X_live, batch_size=1024, verbose=0).ravel()
        live_board = rank_clutch_shooters(splits["live"], nn_live_prob, min_fga=25)
        live_board.to_csv(modeling_dir / "leaderboard_2027_early_q4.csv", index=False)

    # 6.Save Diagnostic Figure
    save_evaluation_plots(
        splits["train"], history, y_test, clutch_mask,
        lr_test_prob, knn_test_prob, nn_test_prob, best_k, modeling_dir / "figures"
    )


if __name__ == "__main__":
    main()
