"""PyTorch deep learning architectures (ANN/MLP, 1D CNN, RNN/LSTM/GRU, Tabular Transformer, Autoencoder)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, OutlierMixin, RegressorMixin, TransformerMixin

from .capabilities import try_import

torch_mod, _, _ = try_import("torch")


def _select_device() -> Any:
    if torch_mod is None:
        return None
    if torch_mod.cuda.is_available():
        return torch_mod.device("cuda")
    return torch_mod.device("cpu")


class _TorchSupervisedMixin:
    """Shared training loop helpers for PyTorch sklearn-compatible classifiers and regressors."""

    def _fit_classification_module(
        self,
        module: Any,
        X_arr: np.ndarray,
        y_idx: np.ndarray,
        n_classes: int,
        epochs: int,
        lr: float,
        batch_size: int,
        weight_decay: float,
        seed: int,
    ) -> Any:
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        device = _select_device()
        module = module.to(device)
        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float32)
        weights = len(y_idx) / (n_classes * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
        optimizer = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=weight_decay)

        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_arr, dtype=torch.float32),
            torch.tensor(y_idx, dtype=torch.long),
        )
        batch = max(8, min(batch_size, len(X_arr)))
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=True, drop_last=False)

        module.train()
        for _ in range(epochs):
            for bx, by in loader:
                if bx.shape[0] == 1:
                    continue
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                logits = module(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

        module.eval()
        return module.to("cpu")

    def _fit_regression_module(
        self,
        module: Any,
        X_arr: np.ndarray,
        y_scaled: np.ndarray,
        epochs: int,
        lr: float,
        batch_size: int,
        weight_decay: float,
        seed: int,
    ) -> Any:
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        device = _select_device()
        module = module.to(device)
        criterion = nn.SmoothL1Loss()
        optimizer = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=weight_decay)

        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_arr, dtype=torch.float32),
            torch.tensor(y_scaled, dtype=torch.float32),
        )
        batch = max(8, min(batch_size, len(X_arr)))
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=True, drop_last=False)

        module.train()
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                preds = module(bx)
                loss = criterion(preds, by)
                loss.backward()
                optimizer.step()

        module.eval()
        return module.to("cpu")


class TorchMLPClassifier(BaseEstimator, ClassifierMixin, _TorchSupervisedMixin):
    """Compact regularized PyTorch ANN/MLP Classifier compatible with sklearn Pipelines."""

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
        import torch.nn as nn

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = len(self.classes_)
        n_features = X_arr.shape[1]

        model = nn.Sequential(
            nn.Linear(n_features, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, max(16, self.hidden_dim // 2)),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(max(16, self.hidden_dim // 2), n_classes),
        )
        self.model_ = self._fit_classification_module(
            model, X_arr, y_idx, n_classes, self.epochs, self.lr, self.batch_size, self.weight_decay, self.random_state
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.model_.eval()
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
        with torch.no_grad():
            return torch.softmax(self.model_(X_t), dim=1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class TorchMLPRegressor(BaseEstimator, RegressorMixin, _TorchSupervisedMixin):
    """Regularized PyTorch ANN/MLP Regressor compatible with sklearn Pipelines."""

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
        import torch.nn as nn

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.y_mean_ = float(y_arr.mean())
        self.y_std_ = float(y_arr.std()) if float(y_arr.std()) > 1e-8 else 1.0
        y_scaled = (y_arr - self.y_mean_) / self.y_std_

        model = nn.Sequential(
            nn.Linear(X_arr.shape[1], self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, max(16, self.hidden_dim // 2)),
            nn.ReLU(),
            nn.Linear(max(16, self.hidden_dim // 2), 1),
        )
        self.model_ = self._fit_regression_module(
            model, X_arr, y_scaled, self.epochs, self.lr, self.batch_size, self.weight_decay, self.random_state
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.model_.eval()
        X_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
        with torch.no_grad():
            scaled = self.model_(X_t).numpy().reshape(-1)
        return scaled * self.y_std_ + self.y_mean_


def _build_cnn1d_net(n_features: int, out_dim: int, channels: int = 32) -> Any:
    import torch.nn as nn

    class _CNN1D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            k = 3 if n_features >= 3 else 1
            pad = 1 if k == 3 else 0
            self.conv = nn.Sequential(
                nn.Conv1d(1, channels, kernel_size=k, padding=pad),
                nn.ReLU(),
                nn.Conv1d(channels, channels, kernel_size=k, padding=pad),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Linear(channels, out_dim)

        def forward(self, x: Any) -> Any:
            h = self.conv(x.unsqueeze(1)).squeeze(-1)
            return self.head(h)

    return _CNN1D()


class TorchCNN1DClassifier(BaseEstimator, ClassifierMixin, _TorchSupervisedMixin):
    """1D Convolutional Neural Network scanning tabular/signal channels."""

    def __init__(self, channels: int = 32, epochs: int = 45, lr: float = 1.5e-3, random_state: int = 42) -> None:
        self.channels = channels
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchCNN1DClassifier":
        if torch_mod is None:
            raise ImportError("PyTorch is not installed.")
        X_arr = np.asarray(X, dtype=np.float32)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        net = _build_cnn1d_net(X_arr.shape[1], len(self.classes_), self.channels)
        self.model_ = self._fit_classification_module(net, X_arr, y_idx, len(self.classes_), self.epochs, self.lr, 64, 1e-4, self.random_state)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.model_.eval()
        with torch.no_grad():
            return torch.softmax(self.model_(torch.tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class TorchCNN1DRegressor(BaseEstimator, RegressorMixin, _TorchSupervisedMixin):
    """1D Convolutional Neural Network regressor."""

    def __init__(self, channels: int = 32, epochs: int = 45, lr: float = 2e-3, random_state: int = 42) -> None:
        self.channels = channels
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchCNN1DRegressor":
        if torch_mod is None:
            raise ImportError("PyTorch is not installed.")
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.y_mean_ = float(y_arr.mean())
        self.y_std_ = float(y_arr.std()) if float(y_arr.std()) > 1e-8 else 1.0
        net = _build_cnn1d_net(X_arr.shape[1], 1, self.channels)
        self.model_ = self._fit_regression_module(net, X_arr, (y_arr - self.y_mean_) / self.y_std_, self.epochs, self.lr, 64, 1e-4, self.random_state)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.model_.eval()
        with torch.no_grad():
            scaled = self.model_(torch.tensor(np.asarray(X, dtype=np.float32))).numpy().reshape(-1)
        return scaled * self.y_std_ + self.y_mean_


def _build_recurrent_net(rnn_type: str, hidden_dim: int, out_dim: int) -> Any:
    import torch.nn as nn

    class _RecurrentNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cell_cls = nn.LSTM if rnn_type == "lstm" else (nn.GRU if rnn_type == "gru" else nn.RNN)
            self.rnn = cell_cls(input_size=1, hidden_size=hidden_dim, batch_first=True)
            self.head = nn.Linear(hidden_dim, out_dim)

        def forward(self, x: Any) -> Any:
            out, _ = self.rnn(x.unsqueeze(-1))
            return self.head(out[:, -1, :])

    return _RecurrentNet()


class TorchSequenceClassifier(BaseEstimator, ClassifierMixin, _TorchSupervisedMixin):
    """PyTorch RNN / LSTM / GRU sequence classifier over ordered feature vectors."""

    def __init__(self, rnn_type: str = "lstm", hidden_dim: int = 48, epochs: int = 45, lr: float = 1.5e-3, random_state: int = 42) -> None:
        self.rnn_type = rnn_type
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchSequenceClassifier":
        if torch_mod is None:
            raise ImportError("PyTorch is not installed.")
        X_arr = np.asarray(X, dtype=np.float32)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        net = _build_recurrent_net(self.rnn_type, self.hidden_dim, len(self.classes_))
        self.model_ = self._fit_classification_module(net, X_arr, y_idx, len(self.classes_), self.epochs, self.lr, 64, 1e-4, self.random_state)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.model_.eval()
        with torch.no_grad():
            return torch.softmax(self.model_(torch.tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class TorchSequenceRegressor(BaseEstimator, RegressorMixin, _TorchSupervisedMixin):
    """PyTorch RNN / LSTM / GRU sequence regressor for regression & time-series lags."""

    def __init__(self, rnn_type: str = "lstm", hidden_dim: int = 48, epochs: int = 55, lr: float = 2e-3, random_state: int = 42) -> None:
        self.rnn_type = rnn_type
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchSequenceRegressor":
        if torch_mod is None:
            raise ImportError("PyTorch is not installed.")
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.y_mean_ = float(y_arr.mean())
        self.y_std_ = float(y_arr.std()) if float(y_arr.std()) > 1e-8 else 1.0
        net = _build_recurrent_net(self.rnn_type, self.hidden_dim, 1)
        self.model_ = self._fit_regression_module(net, X_arr, (y_arr - self.y_mean_) / self.y_std_, self.epochs, self.lr, 64, 1e-4, self.random_state)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.model_.eval()
        with torch.no_grad():
            scaled = self.model_(torch.tensor(np.asarray(X, dtype=np.float32))).numpy().reshape(-1)
        return scaled * self.y_std_ + self.y_mean_


def _build_tabular_transformer_net(n_features: int, d_model: int, out_dim: int) -> Any:
    import torch
    import torch.nn as nn

    class _TabTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Per-feature token linear projection (FT-Transformer style tokenizer)
            self.feat_weight = nn.Parameter(torch.randn(n_features, d_model) * 0.05)
            self.feat_bias = nn.Parameter(torch.zeros(n_features, d_model))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=0.1, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
            self.head = nn.Linear(d_model, out_dim)

        def forward(self, x: Any) -> Any:
            tokens = x.unsqueeze(-1) * self.feat_weight.unsqueeze(0) + self.feat_bias.unsqueeze(0)
            z = self.encoder(tokens)
            return self.head(z.mean(dim=1))

    return _TabTransformer()


class TorchTabularTransformerClassifier(BaseEstimator, ClassifierMixin, _TorchSupervisedMixin):
    """FT-Transformer-style feature-token self-attention Classifier."""

    def __init__(self, d_model: int = 32, epochs: int = 45, lr: float = 1.5e-3, random_state: int = 42) -> None:
        self.d_model = d_model
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchTabularTransformerClassifier":
        if torch_mod is None:
            raise ImportError("PyTorch is not installed.")
        X_arr = np.asarray(X, dtype=np.float32)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        net = _build_tabular_transformer_net(X_arr.shape[1], self.d_model, len(self.classes_))
        self.model_ = self._fit_classification_module(net, X_arr, y_idx, len(self.classes_), self.epochs, self.lr, 64, 1e-4, self.random_state)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.model_.eval()
        with torch.no_grad():
            return torch.softmax(self.model_(torch.tensor(np.asarray(X, dtype=np.float32))), dim=1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class TorchTabularTransformerRegressor(BaseEstimator, RegressorMixin, _TorchSupervisedMixin):
    """FT-Transformer-style self-attention Regressor."""

    def __init__(self, d_model: int = 32, epochs: int = 45, lr: float = 2e-3, random_state: int = 42) -> None:
        self.d_model = d_model
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchTabularTransformerRegressor":
        if torch_mod is None:
            raise ImportError("PyTorch is not installed.")
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        self.y_mean_ = float(y_arr.mean())
        self.y_std_ = float(y_arr.std()) if float(y_arr.std()) > 1e-8 else 1.0
        net = _build_tabular_transformer_net(X_arr.shape[1], self.d_model, 1)
        self.model_ = self._fit_regression_module(net, X_arr, (y_arr - self.y_mean_) / self.y_std_, self.epochs, self.lr, 64, 1e-4, self.random_state)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.model_.eval()
        with torch.no_grad():
            scaled = self.model_(torch.tensor(np.asarray(X, dtype=np.float32))).numpy().reshape(-1)
        return scaled * self.y_std_ + self.y_mean_


class TorchAutoencoder(BaseEstimator, OutlierMixin):
    """Symmetric PyTorch Autoencoder for multivariate tabular anomaly detection."""

    def __init__(self, contamination: float = 0.05, epochs: int = 45, lr: float = 2e-3, random_state: int = 42) -> None:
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
        errors = self._reconstruction_errors(X)
        return self.threshold_ - errors

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) < 0, -1, 1)


class TorchAutoencoderReducer(BaseEstimator, TransformerMixin):
    """Symmetric PyTorch Deep Autoencoder compressing D features to 2D non-linear representation."""

    def __init__(self, n_components: int = 2, epochs: int = 45, lr: float = 2.5e-3, random_state: int = 42) -> None:
        self.n_components = n_components
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Any = None) -> "TorchAutoencoderReducer":
        if torch_mod is None:
            raise ImportError("PyTorch is not installed.")
        import torch
        import torch.nn as nn

        torch.manual_seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        in_dim = X_arr.shape[1]
        mid_dim = max(8, in_dim // 2)

        self.encoder_ = nn.Sequential(
            nn.Linear(in_dim, mid_dim),
            nn.Tanh(),
            nn.Linear(mid_dim, self.n_components),
        )
        self.decoder_ = nn.Sequential(
            nn.Linear(self.n_components, mid_dim),
            nn.Tanh(),
            nn.Linear(mid_dim, in_dim),
        )
        params = list(self.encoder_.parameters()) + list(self.decoder_.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-4)
        criterion = nn.MSELoss()

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.tensor(X_arr, dtype=torch.float32)),
            batch_size=max(16, min(128, len(X_arr))),
            shuffle=True,
        )
        self.encoder_.train()
        self.decoder_.train()
        for _ in range(self.epochs):
            for (bx,) in loader:
                optimizer.zero_grad()
                loss = criterion(self.decoder_(self.encoder_(bx)), bx)
                loss.backward()
                optimizer.step()

        self.encoder_.eval()
        self.decoder_.eval()
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            return self.encoder_(torch.tensor(np.asarray(X, dtype=np.float32))).numpy()

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            return self.decoder_(torch.tensor(np.asarray(Z, dtype=np.float32))).numpy()
