import argparse
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, matthews_corrcoef, f1_score, roc_auc_score, precision_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from joblib import dump
from sklearn.utils import resample


def load_data(input_csv):
    df = pd.read_csv(input_csv)
    X = df.drop(columns=["Label"]).select_dtypes(include=["number"])
    y = df["Label"]
    return X, y


def evaluate(y_true, y_pred, y_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    SN = tp / (tp + fn) if (tp + fn) else 0
    SP = tn / (tn + fp) if (tn + fp) else 0
    ACC = accuracy_score(y_true, y_pred)
    MCC = matthews_corrcoef(y_true, y_pred)
    F1 = f1_score(y_true, y_pred)
    AUC = roc_auc_score(y_true, y_proba)
    Pre = precision_score(y_true, y_pred)

    return {
        "SN": SN,
        "SP": SP,
        "ACC": ACC,
        "MCC": MCC,
        "F1": F1,
        "AUC": AUC,
        "Pre": Pre
    }


def main(args):
    X, y = load_data(args.input_csv)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, stratify=y, random_state=42)
    print(f"\nDataset split: train={len(y_train)}, test={len(y_test)}")

    os.makedirs(args.output_dir, exist_ok=True)
    pd.concat([X_test, y_test], axis=1).to_csv(
        os.path.join(args.output_dir, "independent_test.csv"), index=False)

    # Balance classes via downsampling
    neg = sum(y_train == 0)
    pos = sum(y_train == 1)
    print(f"Train negatives={neg}, positives={pos}, ratio={neg/pos:.4f}")

    X_pos, y_pos = X_train[y_train == 1], y_train[y_train == 1]
    X_neg, y_neg = X_train[y_train == 0], y_train[y_train == 0]

    X_pos_down, y_pos_down = resample(
        X_pos, y_pos, replace=False, n_samples=len(y_neg), random_state=42
    )

    X_train_resampled = pd.concat([X_neg, X_pos_down], axis=0)
    y_train_resampled = pd.concat([y_neg, y_pos_down], axis=0)

    shuffle_idx = np.random.permutation(len(y_train_resampled))
    X_train_resampled = X_train_resampled.iloc[shuffle_idx].reset_index(drop=True)
    y_train_resampled = y_train_resampled.iloc[shuffle_idx].reset_index(drop=True)

    print(f"After resampling: total={len(y_train_resampled)}, pos={sum(y_train_resampled==1)}, neg={sum(y_train_resampled==0)}")

    # Models
    adaboost = AdaBoostClassifier(n_estimators=200, learning_rate=0.1, random_state=42)
    xgb = XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=5,
        use_label_encoder=False, eval_metric='logloss',
        random_state=42, verbosity=0, scale_pos_weight=neg/pos
    )
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10, random_state=42,
        n_jobs=-1, min_samples_split=2, class_weight='balanced'
    )
    gbdt = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
    lgbm = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1, class_weight='balanced')

    soft_voting = VotingClassifier(
        estimators=[('adaboost', adaboost), ('xgb', xgb), ('rf', rf), ('gbdt', gbdt), ('lgbm', lgbm)],
        voting='soft'
    )

    # Cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_results, all_val_preds = [], []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_resampled, y_train_resampled), start=1):
        print(f"=== Fold {fold} ===")
        X_tr, X_val = X_train_resampled.iloc[train_idx], X_train_resampled.iloc[val_idx]
        y_tr, y_val = y_train_resampled.iloc[train_idx], y_train_resampled.iloc[val_idx]

        soft_voting.fit(X_tr, y_tr)
        val_pred = soft_voting.predict(X_val)
        val_proba = soft_voting.predict_proba(X_val)[:, 1]
        val_result = evaluate(y_val, val_pred, val_proba)
        val_result["Fold"] = fold
        all_results.append(val_result)

        val_pred_df = pd.DataFrame({
            "Fold": fold, "True Label": y_val.values,
            "Predicted Label": val_pred, "Predicted Probability": val_proba
        })
        all_val_preds.append(val_pred_df)

    pd.concat(all_val_preds).to_csv(os.path.join(args.output_dir, "cross_val_predictions.csv"), index=False)
    pd.DataFrame(all_results).to_csv(os.path.join(args.output_dir, "cross_val_metrics.csv"), index=False)

    avg_result = {k: np.mean([r[k] for r in all_results]) for k in all_results[0] if k != "Fold"}
    pd.DataFrame([avg_result]).to_csv(os.path.join(args.output_dir, "cross_val_average.csv"), index=False)
    print("\nCross-validation average metrics:", avg_result)

    # Final model training and test evaluation
    soft_voting.fit(X_train_resampled, y_train_resampled)
    test_pred = soft_voting.predict(X_test)
    test_proba = soft_voting.predict_proba(X_test)[:, 1]
    test_result = evaluate(y_test, test_pred, test_proba)

    pd.DataFrame({
        "True Label": y_test, "Predicted Label": test_pred, "Predicted Probability": test_proba
    }).to_csv(os.path.join(args.output_dir, "test_predictions.csv"), index=False)
    pd.DataFrame([test_result]).to_csv(os.path.join(args.output_dir, "test_metrics.csv"), index=False)
    dump(soft_voting, os.path.join(args.output_dir, "final_model.joblib"))

    print("\nIndependent test set metrics:", test_result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True, help="CSV file with features and Label column")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save results")
    args = parser.parse_args()
    main(args)
