"""Train an EOT classifier using the real features from feature_engineering.py.

Compares a scaled LogisticRegression against a HistGradientBoostingClassifier
under 5-fold GroupKFold CV (grouped by turn_id, so no turn leaks across
folds), then refits the better one on all data and saves it.

    python train_v2.py --data_dir eot_data/english --model_out model.joblib
    python train_v2.py --data_dir eot_data/english eot_data/hindi --model_out model.joblib
"""
import argparse

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dataset import build_dataset


def cv_auc(model, X, y, groups, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    aucs = []
    for tr, te in gkf.split(X, y, groups):
        model.fit(X[tr], y[tr])
        p = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, nargs="+",
                     help="one or more data dirs (pooled; turn_ids are "
                          "prefixed per-dir when more than one is given)")
    ap.add_argument("--model_out", default="model.joblib")
    ap.add_argument("--force_model", choices=["logreg", "gbm", "auto"], default="auto",
                     help="skip CV-based winner selection and use this model "
                          "directly; 'auto' (default) picks whichever wins CV")
    args = ap.parse_args()

    X, y, groups, keys, names, _rows = build_dataset(args.data_dir)
    assert None not in y, "labels.csv is missing labels needed for training"
    y = np.array(y)
    print(f"loaded {len(y)} pauses from {len(set(groups))} turns "
          f"({', '.join(args.data_dir)}), {X.shape[1]} features each")

    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])
    gbm = HistGradientBoostingClassifier(
        class_weight="balanced",
        max_depth=3,
        max_iter=150,
        learning_rate=0.05,
        min_samples_leaf=15,
        l2_regularization=1.0,
        max_leaf_nodes=15,
    )

    logreg_auc = cv_auc(logreg, X, y, groups)
    gbm_auc = cv_auc(gbm, X, y, groups)
    print(f"logreg CV ROC-AUC: {logreg_auc:.4f}")
    print(f"gbm    CV ROC-AUC: {gbm_auc:.4f}")

    if args.force_model == "logreg":
        model_type, model, auc = "logreg", logreg, logreg_auc
    elif args.force_model == "gbm":
        model_type, model, auc = "gbm", gbm, gbm_auc
    elif logreg_auc >= gbm_auc:
        model_type, model, auc = "logreg", logreg, logreg_auc
    else:
        model_type, model, auc = "gbm", gbm, gbm_auc

    model.fit(X, y)
    joblib.dump({"model": model, "feature_names": names, "model_type": model_type},
                args.model_out)

    print(f"\nwinner: {model_type} (CV ROC-AUC = {auc:.4f})")
    print(f"saved -> {args.model_out}")


if __name__ == "__main__":
    main()
