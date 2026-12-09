"""Real PyTorch Deep Learning LSTM architectures for Chapter 5."""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


class AutismLSTMNet(nn.Module):
    """2-layer PyTorch LSTM + Dropout + Dense classification head."""

    def __init__(self, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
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
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class PyTorchLSTMClassifier(ClassifierMixin, BaseEstimator):
    """Scikit-learn compatible wrapper around AutismLSTMNet."""

    _estimator_type = "classifier"

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags

    def __init__(
        self,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 1e-3,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        random_state: int = 42,
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.random_state = random_state

    def _to_seq_tensor(self, X: np.ndarray) -> torch.Tensor:
        arr = np.asarray(X, dtype=np.float32)
        return torch.from_numpy(arr).unsqueeze(-1)

    def fit(self, X, y, track_val: bool = False):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        y_arr = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])

        if track_val:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y_arr, test_size=0.2, stratify=y_arr, random_state=self.random_state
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

        self.net_ = AutismLSTMNet(
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=self.batch_size, shuffle=True)

        history = {"epoch": [], "tr_loss": [], "val_loss": [], "tr_acc": [], "val_acc": []}

        for epoch in range(1, self.epochs + 1):
            self.net_.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self.net_(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            if track_val:
                self.net_.eval()
                with torch.no_grad():
                    tr_logits = self.net_(X_tr_t)
                    tr_loss = float(criterion(tr_logits, y_tr_t).item())
                    tr_acc = accuracy_score(y_tr, (torch.sigmoid(tr_logits).numpy() >= 0.5).astype(int))

                    val_logits = self.net_(X_val_t)
                    val_loss = float(criterion(val_logits, y_val_t).item())
                    val_acc = accuracy_score(y_val, (torch.sigmoid(val_logits).numpy() >= 0.5).astype(int))

                history["epoch"].append(epoch)
                history["tr_loss"].append(tr_loss)
                history["val_loss"].append(val_loss)
                history["tr_acc"].append(tr_acc)
                history["val_acc"].append(val_acc)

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

