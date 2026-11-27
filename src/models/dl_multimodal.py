import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
import mlflow
from src.models.ml_models import FEATURE_COLS


class MultiModalMarketDataset(Dataset):
    """Creates sliding time-series windows aligned with daily FinBERT embeddings."""

    def __init__(self, X_tab: np.ndarray, X_text: np.ndarray, y: np.ndarray, seq_len: int = 20):
        self.X_tab = torch.tensor(X_tab, dtype=torch.float32)
        self.X_text = torch.tensor(X_text, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.y) - self.seq_len

    def __getitem__(self, idx: int):
        seq_x = self.X_tab[idx : idx + self.seq_len]       # (seq_len, num_features)
        text_x = self.X_text[idx + self.seq_len - 1]       # (768,)
        target = self.y[idx + self.seq_len - 1]            # scalar
        return seq_x, text_x, target


class MultiModalQuantNet(nn.Module):
    """
    Branch 1: 2-Layer Bi-LSTM + Multi-Head Self-Attention (Temporal Patterns)
    Branch 2: FinBERT Dense Projection (Financial News Context)
    Fusion  : Concatenation -> MLP Classifier
    """

    def __init__(
        self,
        num_tab_features: int,
        text_dim: int = 768,
        hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()

        # Temporal Branch
        self.bilstm = nn.LSTM(
            input_size=num_tab_features,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        attn_dim = hidden_dim * 2
        self.attention = nn.MultiheadAttention(
            embed_dim=attn_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(attn_dim)

        # Text Branch (FinBERT 768 -> 64)
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Multi-Modal Fusion Head
        self.fusion_head = nn.Sequential(
            nn.Linear(attn_dim + 64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, seq_x: torch.Tensor, text_x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.bilstm(seq_x)  # (B, T, 2*H)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        temporal_repr = self.attn_norm(lstm_out + attn_out).mean(dim=1)  # (B, 2*H)

        text_repr = self.text_proj(text_x)  # (B, 64)

        fused = torch.cat([temporal_repr, text_repr], dim=1)
        logits = self.fusion_head(fused).squeeze(-1)
        return logits


def train_multimodal_dl(
    df: pd.DataFrame,
    text_embeddings: np.ndarray,
    seq_len: int = 20,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    save_path: str = "outputs/models/multimodal_quantnet.pt",
) -> dict:
    """Chronological 80/20 split training loop with MLflow tracking."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_raw = df[FEATURE_COLS].to_numpy()
    y_raw = df["target_direction"].to_numpy()

    # Strict chronological split (zero future leakage)
    split_idx = int(len(df) * 0.8)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_raw[:split_idx])
    X_val = scaler.transform(X_raw[split_idx:])

    train_ds = MultiModalMarketDataset(X_train, text_embeddings[:split_idx], y_raw[:split_idx], seq_len)
    val_ds = MultiModalMarketDataset(X_val, text_embeddings[split_idx:], y_raw[split_idx:], seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = MultiModalQuantNet(num_tab_features=len(FEATURE_COLS)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    mlflow.set_experiment("QuantPulse_Deep_Learning")
    best_auc = 0.0

    with mlflow.start_run(run_name="BiLSTM_Attention_FinBERT_Fusion"):
        mlflow.log_params({"seq_len": seq_len, "epochs": epochs, "batch_size": batch_size, "lr": lr})

        print("\n" + "=" * 60)
        print(f" TRAINING MULTI-MODAL Bi-LSTM + ATTENTION + FINBERT ({device})")
        print("=" * 60)

        for epoch in range(1, epochs + 1):
            model.train()
            train_loss = 0.0
            for seq_x, text_x, targets in train_loader:
                seq_x, text_x, targets = seq_x.to(device), text_x.to(device), targets.to(device)
                optimizer.zero_grad()
                logits = model(seq_x, text_x)
                loss = criterion(logits, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()

            # Validation
            model.eval()
            val_probs, val_targets = [], []
            with torch.no_grad():
                for seq_x, text_x, targets in val_loader:
                    seq_x, text_x = seq_x.to(device), text_x.to(device)
                    probs = torch.sigmoid(model(seq_x, text_x)).cpu().numpy()
                    val_probs.extend(probs)
                    val_targets.extend(targets.numpy())

            val_preds = (np.array(val_probs) >= 0.5).astype(int)
            val_acc = accuracy_score(val_targets, val_preds)
            val_auc = roc_auc_score(val_targets, val_probs)
            avg_loss = train_loss / len(train_loader)

            scheduler.step(val_auc)
            mlflow.log_metrics({"train_loss": avg_loss, "val_accuracy": val_acc, "val_roc_auc": val_auc}, step=epoch)

            print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f} | Val AUC: {val_auc:.4f}")

            if val_auc > best_auc:
                best_auc = val_auc
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(model.state_dict(), save_path)

        mlflow.log_metric("best_val_roc_auc", best_auc)
        print("=" * 60)
        print(f"[INFO] Best Validation ROC-AUC: {best_auc:.4f} | Weights saved to {save_path}\n")

    return {"best_val_roc_auc": best_auc}
