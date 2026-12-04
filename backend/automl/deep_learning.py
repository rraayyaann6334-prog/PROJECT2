"""PyTorch neural estimators & autoencoders with scikit-learn compatible APIs."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, OutlierMixin, RegressorMixin

from .capabilities import try_import

torch_mod, _, _ = try_import("torch")


def _select_device() -> Any:
    if torch_mod is None:
        return None
    if torch_mod.cuda.is_available():
        return torch_mod.device("cuda")
    # Keep CPU deterministic & fast for small/medium tabular tensors on Apple Silicon
    return torch_mod.device("cpu")


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Compact regularized PyTorch MLP Classifier compatible with sklearn Pipelines."""

    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.15,
        lr: float = 1e-3,
        epochs: int = 60,
        batch_size: int = 64,
        weight_decay: float = 1e-4,
        random_state: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchMLPClassifier":
        if torch_mod is None:
            raise ImportError("PyTorch is not installed.")
        import torch
        import torch.nn as nn

        torch.manual_seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = len(self.classes_)
        n_features = X_arr.shape[1]

        device = _select_device()
        model = nn.Sequential(
            nn.Linear(n_features, self.hidden_dim),
            nn.BatchNorm1d(self.hidden_dim) if X_arr.shape[0] > 4 else nn.Identity(),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, max(16, self.hidden_dim // 2)),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(max(16, self.hidden_dim // 2), n_classes),
        ).to(device)

        # Compute balanced class weights
        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float32)
        weights = len(y_idx) / (n_classes * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_arr, dtype=torch.float32),
            torch.tensor(y_idx, dtype=torch.long),
        )
        batch = max(8, min(self.batch_size, len(X_arr)))
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=True, drop_last=False)

        model.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                if bx.shape[0] == 1 and isinstance(model[1], nn.BatchNorm1d):
                    continue
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

        model.eval()
        self.model_ = model.to("cpu")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.model_.eval()
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
        with torch.no_grad():
            logits = self.model_(X_t)
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class TorchMLPRegressor(BaseEstimator, RegressorMixin):
    """Regularized PyTorch MLP Regressor compatible with sklearn Pipelines."""

    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        lr: float = 2e-3,
        epochs: int = 70,
        batch_size: int = 64,
        weight_decay: float = 1e-4,
        random_state: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchMLPRegressor":
        if torch_mod is None:
            raise ImportError("PyTorch is not installed.")
        import torch
        import torch.nn as nn

        torch.manual_seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.y_mean_ = float(y_arr.mean())
        self.y_std_ = float(y_arr.std()) if float(y_arr.std()) > 1e-8 else 1.0
        y_scaled = (y_arr - self.y_mean_) / self.y_std_

        n_features = X_arr.shape[1]
        model = nn.Sequential(
            nn.Linear(n_features, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, max(16, self.hidden_dim // 2)),
            nn.ReLU(),
            nn.Linear(max(16, self.hidden_dim // 2), 1),
        )
        criterion = nn.SmoothL1Loss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_arr, dtype=torch.float32),
            torch.tensor(y_scaled, dtype=torch.float32),
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=max(8, min(self.batch_size, len(X_arr))), shuffle=True)

        model.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                preds = model(bx)
                loss = criterion(preds, by)
                loss.backward()
                optimizer.step()

        model.eval()
        self.model_ = model
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.model_.eval()
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
        with torch.no_grad():
            scaled = self.model_(X_t).numpy().reshape(-1)
        return scaled * self.y_std_ + self.y_mean_


class TorchAutoencoder(BaseEstimator, OutlierMixin):
    """Symmetric PyTorch Autoencoder for multivariate tabular anomaly detection."""

    def __init__(
        self,
        contamination: float = 0.05,
        epochs: int = 45,
        lr: float = 2e-3,
        random_state: int = 42,
    ) -> None:
        self.contamination = contamination
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Any = None) -> "TorchAutoencoder":
        if torch_mod is None:
            raise ImportError("PyTorch is not installed.")
        import torch
        import torch.nn as nn

        torch.manual_seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        in_dim = X_arr.shape[1]
        mid_dim = max(4, in_dim // 2)
        latent_dim = max(2, in_dim // 4)

        model = nn.Sequential(
            nn.Linear(in_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, in_dim),
        )
        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)

        tensor_x = torch.tensor(X_arr, dtype=torch.float32)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(tensor_x),
            batch_size=max(16, min(128, len(X_arr))),
            shuffle=True,
        )
        model.train()
        for _ in range(self.epochs):
            for (bx,) in loader:
                optimizer.zero_grad()
                recon = model(bx)
                loss = criterion(recon, bx)
                loss.backward()
                optimizer.step()

        model.eval()
        self.model_ = model
        errors = self._reconstruction_errors(X_arr)
        self.threshold_ = float(np.quantile(errors, max(0.5, min(0.995, 1.0 - self.contamination))))
        return self

    def _reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        import torch

        X_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
        with torch.no_grad():
            recon = self.model_(X_t).numpy()
        return np.mean((np.asarray(X, dtype=np.float32) - recon) ** 2, axis=1)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Higher score = more normal; negative/below-threshold = anomaly (sklearn convention)."""
        errors = self._reconstruction_errors(X)
        return self.threshold_ - errors

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return np.where(scores < 0, -1, 1)
