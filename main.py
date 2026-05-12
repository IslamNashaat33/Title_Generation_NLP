"""
main.py — End-to-End Pipeline Orchestrator
============================================
Runs the complete title generation pipeline:
  1. Load dataset
  2. Preprocess (clean, tokenize, pad)
  3. Load pre-trained embeddings (GloVe, optional)
  4. Build model (Bidirectional Encoder + Decoder with Attention)
  5. Train with teacher forcing + LR scheduling
  6. Evaluate with BLEU/ROUGE (beam search decoding)
  7. Generate example predictions
  8. Save model and tokenizers

Usage:
    python main.py
"""

import os
import sys
import tensorflow as tf

# ── Project imports ──
import config
from data_loader import load_and_split_data
from preprocessing import preprocess_data, save_tokenizers
from model import build_and_summarize_model
from train import train_model
from evaluate import evaluate_model
from inference import generate_titles


def main():
    """
    Full pipeline: Load → Preprocess → Embed → Build → Train → Evaluate → Predict.
    """
    print("\n" + "=" * 60)
    print("  SEQ2SEQ TITLE GENERATION - FULL PIPELINE")
    print("=" * 60)
    print(f"  TensorFlow version: {tf.__version__}")
    print(f"  GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")

    # List available GPUs
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            print(f"  GPU device: {gpu.name}")
        # Allow memory growth to avoid allocating all GPU memory at once
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("  Running on CPU (training will be slower)")

    print(f"  Output directory: {config.SAVED_MODELS_DIR}")
    print()

    # ──────────────────────────────────────────
    # STEP 1: Load Dataset
    # ──────────────────────────────────────────
    train_chats, val_chats, train_titles, val_titles = load_and_split_data()

    # ──────────────────────────────────────────
    # STEP 2: Preprocess
    # ──────────────────────────────────────────
    data = preprocess_data(train_chats, val_chats, train_titles, val_titles)

    # Save tokenizers for later inference
    save_tokenizers(data["encoder_tokenizer"], data["decoder_tokenizer"])

    # ──────────────────────────────────────────
    # STEP 2.5: Load Pre-trained Embeddings
    # ──────────────────────────────────────────
    encoder_embedding_matrix = None
    decoder_embedding_matrix = None

    if config.USE_PRETRAINED_EMBEDDINGS:
        if os.path.exists(config.GLOVE_PATH):
            from embeddings import load_glove_embeddings

            print("=" * 60)
            print("STEP 2.5: Loading Pre-trained GloVe Embeddings")
            print("=" * 60)

            print("\n  Loading encoder embeddings...")
            encoder_embedding_matrix = load_glove_embeddings(
                config.GLOVE_PATH,
                data["encoder_tokenizer"].word_index,
                config.EMBEDDING_DIM,
                data["encoder_vocab_size"],
            )

            print("\n  Loading decoder embeddings...")
            decoder_embedding_matrix = load_glove_embeddings(
                config.GLOVE_PATH,
                data["decoder_tokenizer"].word_index,
                config.EMBEDDING_DIM,
                data["decoder_vocab_size"],
            )
            print()
        else:
            print(f"\n  NOTE: GloVe file not found at {config.GLOVE_PATH}")
            print(f"  Training embeddings from scratch.")
            print(f"  To use GloVe, download glove.6B.zip from:")
            print(f"    https://nlp.stanford.edu/projects/glove/")
            print(f"  and extract glove.6B.200d.txt to the project directory.\n")

    # ──────────────────────────────────────────
    # STEP 3: Build Model
    # ──────────────────────────────────────────
    encoder, decoder = build_and_summarize_model(
        encoder_vocab_size=data["encoder_vocab_size"],
        decoder_vocab_size=data["decoder_vocab_size"],
        max_encoder_len=data["max_encoder_len"],
        encoder_embedding_matrix=encoder_embedding_matrix,
        decoder_embedding_matrix=decoder_embedding_matrix,
    )

    # ──────────────────────────────────────────
    # STEP 4: Train
    # ──────────────────────────────────────────
    encoder, decoder = train_model(encoder, decoder, data)

    # ──────────────────────────────────────────
    # STEP 5: Evaluate (BLEU & ROUGE)
    # ──────────────────────────────────────────
    results = evaluate_model(
        encoder, decoder,
        data["encoder_tokenizer"],
        data["decoder_tokenizer"],
        val_chats, data["val_titles_clean"],
        data["max_encoder_len"],
        num_samples=100,
    )

    # ──────────────────────────────────────────
    # STEP 6: Example Predictions
    # ──────────────────────────────────────────
    generate_titles(
        encoder, decoder,
        data["encoder_tokenizer"],
        data["decoder_tokenizer"],
        val_chats,
        data["max_encoder_len"],
        num_examples=10,
    )

    # ──────────────────────────────────────────
    # DONE
    # ──────────────────────────────────────────
    print("=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Model weights saved to: {config.SAVED_MODELS_DIR}")
    print(f"  Tokenizers saved to:    {config.SAVED_MODELS_DIR}")
    print()
    print("  To generate a title for new text, use:")
    print("    from inference import decode_title")
    print("    from preprocessing import load_tokenizers")
    print('    title = decode_title(encoder, decoder, enc_tok, dec_tok, "your chat text", max_len)')
    print()


if __name__ == "__main__":
    main()
