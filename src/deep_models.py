"""Regularized PyTorch Deep Learning architectures (M-Net, CNN, LSTM, Proposed LSTM) with Early Stopping."""

import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


class MNet1D(nn.Module):
    """Regularized Multi-scale 1D Convolutional Network (M-Net) with kernels k=1, 3, 5."""

    def __init__(self, dropout: float = 0.35):
        super().__init__()
        self.branch1 = nn.Sequential(nn.Conv1d(1, 12, kernel_size=1), nn.ReLU())
        self.branch3 = nn.Sequential(nn.Conv1d(1, 12, kernel_size=3, padding=1), nn.ReLU())
        self.branch5 = nn.Sequential(nn.Conv1d(1, 12, kernel_size=5, padding=2), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(36, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        f = torch.cat([self.branch1(xt), self.branch3(xt), self.branch5(xt)], dim=1)
        return self.head(self.pool(f).squeeze(-1)).squeeze(-1)


class CNN1D(nn.Module):
    """Regularized 1D Convolutional Neural Network (CNN) baseline."""

    def __init__(self, dropout: float = 0.35):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 24, kernel_size=3, padding=1),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(24, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        return self.head(self.conv(xt).squeeze(-1)).squeeze(-1)


class StandardLSTMNet(nn.Module):
    """Regularized 1-layer LSTM baseline (LIME+LSTM)."""

    def __init__(self, hidden_size: int = 32, dropout: float = 0.35):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class ProposedLSTMNet(nn.Module):
    """Regularized 2-layer LSTM + Dropout + Dense classification head."""

    def __init__(self, hidden_size: int = 48, num_layers: int = 2, dropout: float = 0.35):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 24),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class PyTorchTabularSeqClassifier(ClassifierMixin, BaseEstimator):
    """Scikit-learn compatible PyTorch wrapper with Weight Decay, Dropout & Early Stopping."""

    _estimator_type = "classifier"

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags

    def __init__(
        self,
        arch: str = "proposed_lstm",
        epochs: int = 120,
        batch_size: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        dropout: float = 0.35,
        patience: int = 20,
        early_stopping: bool = True,
        random_state: int = 42,
    ):
        self.arch = arch
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.patience = patience
        self.early_stopping = early_stopping
        self.random_state = random_state

    def _build_net(self) -> nn.Module:
        if self.arch == "mnet":
            return MNet1D(dropout=self.dropout)
        if self.arch == "cnn":
            return CNN1D(dropout=self.dropout)
        if self.arch == "lstm":
            return StandardLSTMNet(dropout=self.dropout)
        if self.arch == "proposed_lstm":
            return ProposedLSTMNet(dropout=self.dropout)
        raise ValueError(f"Unknown arch: {self.arch}")

    def _to_seq_tensor(self, X: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(X, dtype=np.float32)).unsqueeze(-1)

    def fit(self, X, y, track_val: bool = False):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        y_arr = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])

        use_val = track_val or self.early_stopping
        if use_val:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y_arr, test_size=0.15, stratify=y_arr, random_state=self.random_state
            )
            X_val_t = self._to_seq_tensor(X_val)
            y_val_t = torch.from_numpy(y_val)
        else:
            X_tr, y_tr = X, y_arr

        X_tr_t = self._to_seq_tensor(X_tr)
        y_tr_t = torch.from_numpy(y_tr)

        pos_count = max(1.0, float((y_tr == 1).sum()))
        neg_count = max(1.0, float((y_tr == 0).sum()))
        pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32)

        self.net_ = self._build_net()
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=self.batch_size, shuffle=True)

        history = {"epoch": [], "tr_loss": [], "val_loss": [], "tr_acc": [], "val_acc": []}
        best_val_loss = float("inf")
        best_state = None
        wait = 0

        for epoch in range(1, self.epochs + 1):
            self.net_.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self.net_(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), max_norm=1.0)
                optimizer.step()

            if use_val:
                self.net_.eval()
                with torch.no_grad():
                    tr_logits = self.net_(X_tr_t)
                    tr_loss = float(criterion(tr_logits, y_tr_t).item())
                    tr_acc = accuracy_score(y_tr, (torch.sigmoid(tr_logits).numpy() >= 0.5).astype(int))

                    val_logits = self.net_(X_val_t)
                    val_loss = float(criterion(val_logits, y_val_t).item())
                    val_acc = accuracy_score(y_val, (torch.sigmoid(val_logits).numpy() >= 0.5).astype(int))

                if track_val:
                    history["epoch"].append(epoch)
                    history["tr_loss"].append(tr_loss)
                    history["val_loss"].append(val_loss)
                    history["tr_acc"].append(tr_acc)
                    history["val_acc"].append(val_acc)

                if self.early_stopping:
                    if val_loss < best_val_loss - 1e-4:
                        best_val_loss = val_loss
                        best_state = copy.deepcopy(self.net_.state_dict())
                        wait = 0
                    else:
                        wait += 1
                        if wait >= self.patience:
                            break

        if self.early_stopping and best_state is not None:
            self.net_.load_state_dict(best_state)

        self.history_ = pd.DataFrame(history) if track_val else None
        return self

    def predict_proba(self, X) -> np.ndarray:
        self.net_.eval()
        X_t = self._to_seq_tensor(X)
        with torch.no_grad():
            probs_pos = torch.sigmoid(self.net_(X_t)).numpy()
        return np.column_stack([1.0 - probs_pos, probs_pos])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
