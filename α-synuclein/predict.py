import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import argparse

# === Model Definition ===
class MLPWithMultiheadAttentionFlexible(nn.Module):
    def __init__(self, input_dim, embed_dim=64, num_heads=4, mlp_units=512, dropout_rate=0.6):
        super().__init__()
        self.embed_dim = embed_dim
        self.new_dim = ((input_dim + embed_dim - 1) // embed_dim) * embed_dim
        self.seq_len = self.new_dim // embed_dim

        self.input_proj = nn.Linear(input_dim, self.new_dim)
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)

        self.mlp = nn.Sequential(
            nn.Linear(self.new_dim, mlp_units),
            nn.BatchNorm1d(mlp_units),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(mlp_units, mlp_units // 2),
            nn.BatchNorm1d(mlp_units // 2),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(mlp_units // 2, mlp_units // 4),
            nn.BatchNorm1d(mlp_units // 4),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(mlp_units // 4, 1)
        )

    def forward(self, x):
        batch_size = x.size(0)
        x = self.input_proj(x)
        x = x.view(batch_size, self.seq_len, self.embed_dim)
        attn_output, _ = self.attention(x, x, x)
        attn_output = attn_output.reshape(batch_size, -1)
        return self.mlp(attn_output).squeeze(1)

# === Feature preprocessing ===
def preprocess_features(df, encoder, mean, std, expected_columns):
    cat_features = ['amino_acid', 'dssp_sec']
    protT5_cols = sorted([c for c in df.columns if c.startswith('protT5_')])
    numeric_features = protT5_cols + ['hydrophobicity', 'polarity', 'asa', 'phi', 'psi', 'flexibility']

    # OneHot Encoding
    cat_data = df[cat_features].fillna('-')
    cat_enc = encoder.transform(cat_data)
    cat_columns = [col for col in expected_columns if col.startswith('amino_acid_') or col.startswith('dssp_sec_')]
    cat_df = pd.DataFrame(cat_enc, columns=encoder.get_feature_names_out(cat_features), index=df.index)
    cat_df = cat_df[cat_columns]

    # Numerical normalization
    num_columns = [col for col in expected_columns if col not in cat_columns]
    num_data = df[numeric_features].copy()
    missing_num = set(num_columns) - set(num_data.columns)
    for col in missing_num:
        num_data[col] = 0.0
    existing_cols = list(set(num_data.columns) & set(num_columns))
    num_std = pd.DataFrame(index=df.index)
    for col in num_columns:
        if col in existing_cols:
            num_std[col] = (num_data[col] - mean[col]) / std[col]
        else:
            num_std[col] = 0.0

    all_features = pd.concat([cat_df, num_std], axis=1)[expected_columns]
    if all_features.isnull().values.any():
        all_features.fillna(0, inplace=True)

    return all_features.values

# === Accuracy calculation ===
def calculate_accuracy(true_labels, pred_labels):
    if true_labels is None or pred_labels is None:
        return None, None, None
    min_len = min(len(true_labels), len(pred_labels))
    true_labels = true_labels[:min_len]
    pred_labels = pred_labels[:min_len]
    accuracy = accuracy_score(true_labels, pred_labels)
    cm = confusion_matrix(true_labels, pred_labels)
    report = classification_report(true_labels, pred_labels, target_names=["非IDR", "IDR"])
    return accuracy, cm, report

# === Prediction function ===
def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.input_csv)

    true_labels = df[args.true_label_column].values if args.true_label_column in df.columns else None
    encoder = joblib.load(args.encoder_path)
    mean_std = np.load(args.mean_std_path)
    with open(args.feature_columns_path) as f:
        expected_columns = [line.strip() for line in f]
    mean = pd.Series(mean_std['mean'], index=expected_columns)
    std = pd.Series(mean_std['std'], index=expected_columns)

    features = preprocess_features(df, encoder, mean, std, expected_columns)
    model = MLPWithMultiheadAttentionFlexible(input_dim=features.shape[1], embed_dim=64, num_heads=4)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    with torch.no_grad():
        X_tensor = torch.tensor(features, dtype=torch.float32).to(device)
        probs = torch.sigmoid(model(X_tensor)).cpu().numpy()

    pred_labels = (probs >= args.threshold).astype(int)
    df['IDR_score'] = probs
    df['IDR_pred'] = pred_labels

    if true_labels is not None:
        accuracy, confusion_mat, report = calculate_accuracy(true_labels, pred_labels)
        with open(args.accuracy_report_path, "w") as f:
            f.write(f"protein: {os.path.basename(args.input_csv)}\n")
            f.write(f"Accuracy: {accuracy:.4f}\n\n")
            f.write("Confusion Matrix:\n")
            f.write(np.array2string(confusion_mat))
            f.write("\n\nClassification Report:\n")
            f.write(report)

    df.to_csv(args.output_csv, index=False)
    print(f"Prediction saved to {args.output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict IDR from single protein features")
    parser.add_argument("--input_csv", required=True, help="Path to input feature CSV")
    parser.add_argument("--output_csv", help="Path to save predictions")
    parser.add_argument("--encoder_path", default="./onehot_encoder.pkl", help="Path to onehot encoder .pkl")
    parser.add_argument("--mean_std_path", default="./mean_std.npz", help="Path to mean_std.npz")
    parser.add_argument("--model_path", default="./final_model.pth", help="Path to trained model .pth")
    FEATURE_COLUMNS_PATH = "./feature_columns.txt"
    parser.add_argument("--accuracy_report_path", default="./accuracy_report.txt", help="Where to save accuracy report")
    parser.add_argument("--threshold", type=float, default=0.5, help="Prediction threshold")
    parser.add_argument("--true_label_column", default="is_idr", help="Column name for true label (if available)")
    args = parser.parse_args()
    if not args.output_csv:
        args.output_csv = args.input_csv.replace(".csv", "_predictions.csv")
    args.feature_columns_path = FEATURE_COLUMNS_PATH
    predict(args)
