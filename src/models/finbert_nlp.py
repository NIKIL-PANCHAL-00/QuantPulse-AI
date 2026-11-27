import os
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel


MODEL_NAME = "ProsusAI/finbert"


def load_or_generate_headlines(df: pd.DataFrame, news_csv: str = "data/raw/news.csv") -> list[str]:
    """
    Loads real daily headlines from news_csv (columns: Date, Headline) if available.
    Otherwise generates regime-aligned sample headlines so the pipeline runs end-to-end.
    """
    if os.path.exists(news_csv):
        news_df = pd.read_csv(news_csv, parse_dates=["Date"]).set_index("Date")
        aligned = news_df.reindex(df.index)["Headline"].fillna("Markets trade steady amid mixed global cues.")
        return aligned.tolist()

    print("[WARN] data/raw/news.csv not found. Using regime-aligned sample headlines for pipeline testing.")
    templates = {
        0: "Equities rally on strong earnings growth and stable macroeconomic outlook.",
        1: "Markets consolidate in a narrow range as investors await central bank signals.",
        2: "Sharp sell-off hits equities amid heightened volatility and global risk aversion.",
    }
    return [templates.get(int(r), templates[1]) for r in df["market_regime"]]


def extract_finbert_embeddings(
    headlines: list[str],
    batch_size: int = 64,
    cache_path: str = "data/processed/finbert_embeddings.npy",
) -> np.ndarray:
    """
    Extracts 768-dim [CLS] embeddings from ProsusAI/finbert using batched inference.
    Caches output to disk so re-runs are instant.
    """
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        if len(cached) == len(headlines):
            print(f"[INFO] Loaded cached FinBERT embeddings from {cache_path} | Shape: {cached.shape}")
            return cached

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Extracting FinBERT embeddings on {device} for {len(headlines)} days...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    all_embeddings = []
    with torch.no_grad():
        for i in range(0, len(headlines), batch_size):
            batch_texts = headlines[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(device)

            outputs = model(**enc)
            # Extract [CLS] token representation: shape (batch, 768)
            cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(cls_emb)

    embeddings = np.vstack(all_embeddings).astype(np.float32)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, embeddings)
    print(f"[INFO] Saved FinBERT embeddings to {cache_path} | Shape: {embeddings.shape}")
    return embeddings
