import os
import random
import argparse
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import resample
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ResidueDataset(Dataset):
    def __init__(self, features, labels):
        self.X = torch.tensor(features.values, dtype=torch.float32)
        self.y = torch.tensor(labels.values, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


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


def preprocess_features(train_df, val_df, test_df):
    cat_features = ['amino_acid', 'dssp_sec']
    protT5_cols = [c for c in train_df.columns if c.startswith('protT5_')]
    numeric_cols = protT5_cols + ['hydrophobicity', 'polarity', 'asa', 'phi', 'psi', 'flexibility']

    encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')
    encoder.fit(train_df[cat_features].fillna('-'))

    def transform(df):
        cat_enc = encoder.transform(df[cat_features].fillna('-'))
        cat_df = pd.DataFrame(cat_enc, columns=encoder.get_feature_names_out(cat_features), index=df.index)
        features = pd.concat([cat_df, df[numeric_cols]], axis=1)
        return features

    train_features = transform(train_df)
    val_features = transform(val_df)
    test_features = transform(test_df)

    mean = train_features.mean()
    std = train_features.std() + 1e-6
    train_features = (train_features - mean) / std
    val_features = (val_features - mean) / std
    test_features = (test_features - mean) / std

    return train_features, val_features, test_features, encoder, mean, std


def evaluate(model, dataloader, device):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            probs = torch.sigmoid(model(X))
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    preds = np.array(all_probs) > 0.5
    return {
        'accuracy': accuracy_score(all_labels, preds),
        'roc_auc': roc_auc_score(all_labels, all_probs),
        'f1': f1_score(all_labels, preds),
        'precision': precision_score(all_labels, preds),
        'recall': recall_score(all_labels, preds)
    }


def train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs, patience, save_path):
    best_auc = 0.0
    patience_counter = 0
    history = []

    for epoch in range(epochs):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()

        val_metrics = evaluate(model, val_loader, device)
        history.append({"epoch": epoch + 1, **val_metrics})
        print(f"Epoch {epoch+1:02d} | " + " | ".join([f"{k}: {v:.4f}" for k, v in val_metrics.items()]))

        if val_metrics['roc_auc'] > best_auc:
            best_auc = val_metrics['roc_auc']
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            print("  -> Saved best model")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    return save_path, history


def main(args):
    print(f"Using device: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    print(f"Loading data from {args.data_path} ...")
    data = pd.read_csv(args.data_path)
    protein_ids = data['protein_id'].unique()
    test_proteins = np.random.choice(protein_ids, size=int(len(protein_ids) * 0.1), replace=False)

    test_df = data[data['protein_id'].isin(test_proteins)].reset_index(drop=True)
    test_pos = test_df[test_df['is_idr'] == 1]
    test_neg = resample(test_df[test_df['is_idr'] == 0], replace=False, n_samples=int(len(test_pos) / 2), random_state=args.seed)
    test_df = pd.concat([test_pos, test_neg]).sample(frac=1, random_state=args.seed).reset_index(drop=True)

    train_df = data[~data['protein_id'].isin(test_proteins)].reset_index(drop=True)
    train_pos = train_df[train_df['is_idr'] == 1]
    train_neg = train_df[train_df['is_idr'] == 0].sample(n=int(len(train_pos) * 0.5), random_state=args.seed)
    balanced_train_df = pd.concat([train_pos, train_neg]).sample(frac=1, random_state=args.seed).reset_index(drop=True)

    train_df, val_df = train_test_split(
        balanced_train_df, test_size=0.2, stratify=balanced_train_df['is_idr'], random_state=args.seed
    )

    y_train, y_val, y_test = train_df['is_idr'], val_df['is_idr'], test_df['is_idr']
    X_train, X_val, X_test, encoder, mean, std = preprocess_features(train_df, val_df, test_df)

    # Save encoder and normalization parameters
    joblib.dump(encoder, Path(args.output_dir) / "onehot_encoder.pkl")
    np.savez(Path(args.output_dir) / "mean_std.npz", mean=mean.values, std=std.values)

    train_loader = DataLoader(ResidueDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(ResidueDataset(X_val, y_val), batch_size=args.batch_size)
    test_loader = DataLoader(ResidueDataset(X_test, y_test), batch_size=args.batch_size)

    model = MLPWithMultiheadAttentionFlexible(input_dim=X_train.shape[1]).to(device)
    pos_weight = torch.tensor([len(train_neg) / len(train_pos)]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"Start training for {args.epochs} epochs...")
    best_model_path, history = train_model(model, train_loader, val_loader, criterion, optimizer,
                                           device, args.epochs, args.patience,
                                           Path(args.output_dir) / "best_model.pth")

    pd.DataFrame(history).to_csv(Path(args.output_dir) / "val_metrics.csv", index=False)

    # Test
    print("Loading best model and evaluating on test set...")
    model.load_state_dict(torch.load(best_model_path))
    metrics = evaluate(model, test_loader, device)
    pd.DataFrame([metrics]).to_csv(Path(args.output_dir) / "test_metrics.csv", index=False)
    print("\nTest set metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MLP+Attention for Protein IDR Prediction")
    parser.add_argument("--data_path", type=str, required=True, help="Path to dataset CSV")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save models and results")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for training and evaluation")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="Weight decay for optimizer")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    main(args)
