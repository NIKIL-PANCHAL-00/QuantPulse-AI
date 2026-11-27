import pandas as pd
from src.models.finbert_nlp import load_or_generate_headlines, extract_finbert_embeddings
from src.models.dl_multimodal import train_multimodal_dl


def main():
    # Load Phase 3 output
    df = pd.read_csv("data/processed/features_ml_ready.csv", index_col=0, parse_dates=True)

    # Step 1: Extract FinBERT NLP Embeddings
    headlines = load_or_generate_headlines(df)
    text_embeddings = extract_finbert_embeddings(headlines, batch_size=64)

    # Step 2: Train PyTorch Multi-Modal Bi-LSTM + Attention + FinBERT
    train_multimodal_dl(df, text_embeddings, seq_len=20, epochs=20, batch_size=32, lr=1e-3)


if __name__ == "__main__":
    main()
