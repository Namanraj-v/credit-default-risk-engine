import argparse
import copy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from src.features import TARGET_COL, add_domain_features
from src.preprocess import build_preprocessor

DATA_PATH = Path("data/raw/application_train.csv")
ARTIFACTS_DIR = Path("artifacts")


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LoanNet(nn.Module):
    """Deep tabular MLP for credit default risk classification."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns raw logits (sigmoid applied inside BCEWithLogitsLoss or at inference)
        return self.net(x).squeeze(1)


def train_one_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    epochs: int,
    batch_size: int,
    patience: int,
    device: torch.device,
):
    model = LoanNet(in_dim=X_tr.shape[1]).to(device)

    # Class imbalance handling: negatives / positives (~11.5 for 8% default rate)
    pos_count = max(int((y_tr == 1).sum()), 1)
    neg_count = int((y_tr == 0).sum())
    pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    train_ds = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    X_va_tensor = torch.tensor(X_va, dtype=torch.float32, device=device)

    best_auc = 0.0
    best_probs = None
    best_epoch = 1
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        # Validation check
        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_va_tensor)).cpu().numpy()

        val_auc = roc_auc_score(y_va, val_probs)
        if val_auc > best_auc:
            best_auc = val_auc
            best_probs = val_probs.copy()
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    return best_probs, best_auc, best_epoch


def main():
    parser = argparse.ArgumentParser(description="Train 5-fold PyTorch LoanNet")
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()

    set_seed(42)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load exact same rows as train_gbdt.py
    df = pd.read_csv(DATA_PATH, nrows=args.sample_rows)
    y = df[TARGET_COL].values
    X = add_domain_features(df)

    # 2. 5-Fold Stratified CV (exact same split as train_gbdt.py)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_nn = np.zeros(len(df), dtype=np.float64)
    best_epochs = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        # Fit scaled preprocessor STRICTLY inside each fold
        prep = build_preprocessor(scale_numeric=True)
        X_tr = prep.fit_transform(X.iloc[train_idx])
        X_va = prep.transform(X.iloc[val_idx])

        val_probs, val_auc, best_ep = train_one_fold(
            X_tr, y[train_idx], X_va, y[val_idx],
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            device=device,
        )
        oof_nn[val_idx] = val_probs
        best_epochs.append(best_ep)
        print(f"Fold {fold} | LoanNet AUC: {val_auc:.4f} (best epoch: {best_ep})")

    overall_nn_auc = roc_auc_score(y, oof_nn)
    print(f"\nOverall OOF | PyTorch LoanNet ROC-AUC: {overall_nn_auc:.4f}")
    np.save(ARTIFACTS_DIR / "oof_nn.npy", oof_nn)

    # 3. Refit final production scaler & LoanNet on 100% of loaded data
    final_epochs = max(int(round(np.mean(best_epochs))), 5)
    print(f"\nRefitting final LoanNet on full data for {final_epochs} epochs...")

    final_scaler = build_preprocessor(scale_numeric=True)
    X_full = final_scaler.fit_transform(X)

    pos_count = max(int((y == 1).sum()), 1)
    neg_count = int((y == 0).sum())
    pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32, device=device)

    final_model = LoanNet(in_dim=X_full.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=1e-3)

    full_ds = TensorDataset(
        torch.tensor(X_full, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    full_loader = DataLoader(full_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    final_model.train()
    for _ in range(final_epochs):
        for xb, yb in full_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(final_model(xb), yb)
            loss.backward()
            optimizer.step()

    joblib.dump(final_scaler, ARTIFACTS_DIR / "nn_scaler.joblib")
    torch.save(
        {"in_dim": X_full.shape[1], "state_dict": copy.deepcopy(final_model.cpu().state_dict())},
        ARTIFACTS_DIR / "loannet.pt",
    )
    print("Saved artifacts/oof_nn.npy, artifacts/nn_scaler.joblib, and artifacts/loannet.pt!")


if __name__ == "__main__":
    main()