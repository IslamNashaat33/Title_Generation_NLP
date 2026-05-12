"""
preprocessing.py — Text Cleaning, Tokenization & Sequence Building
====================================================================
Handles all text preprocessing:
  1. Clean text (lowercase, remove symbols)
  2. Add <start>/<end> tokens to decoder targets
  3. Fit tokenizers (separate for encoder and decoder)
  4. Convert text to padded integer sequences
  5. Compute efficient sequence lengths from data statistics
"""

import re
import pickle
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import config


# ─────────────────────────────────────────────
# 1. TEXT CLEANING
# ─────────────────────────────────────────────
def clean_text(text):
    """
    Clean a single text string:
      - Convert to lowercase
      - Keep only letters, digits, spaces, and basic punctuation
      - Collapse multiple spaces
      - Strip leading/trailing whitespace

    Args:
        text (str): Raw text

    Returns:
        str: Cleaned text
    """
    text = text.lower()
    # Remove everything except letters, digits, spaces, and basic punctuation
    text = re.sub(r"[^a-z0-9\s.,!?'\-]", " ", text)
    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def add_decoder_tokens(title):
    """
    Wrap a title with start and end tokens for decoder input/target.

    Example:
        "finding a restaurant" → "<start> finding a restaurant <end>"

    Args:
        title (str): Cleaned title text

    Returns:
        str: Title with special tokens
    """
    return f"{config.START_TOKEN} {title} {config.END_TOKEN}"


# ─────────────────────────────────────────────
# 2. TOKENIZER FITTING
# ─────────────────────────────────────────────
def build_tokenizer(texts, vocab_size, oov_token=config.OOV_TOKEN):
    """
    Fit a Keras Tokenizer on a list of texts.

    The tokenizer maps each word to a unique integer index.
    Index 0 is reserved for padding. Index 1 is reserved for OOV.

    Args:
        texts (list[str]): Texts to fit on
        vocab_size (int): Maximum vocabulary size
        oov_token (str): Token for out-of-vocabulary words

    Returns:
        Tokenizer: Fitted tokenizer object
    """
    tokenizer = Tokenizer(
        num_words=vocab_size,
        oov_token=oov_token,
        filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n',
    )
    tokenizer.fit_on_texts(texts)
    return tokenizer


# ─────────────────────────────────────────────
# 3. SEQUENCE LENGTH COMPUTATION
# ─────────────────────────────────────────────
def compute_sequence_lengths(tokenizer, texts, percentile=95):
    """
    Compute sequence length statistics and return the optimal max length.

    Uses the specified percentile to avoid wasting memory on outliers.
    For example, the 95th percentile means 95% of sequences will be
    fully represented without truncation.

    Args:
        tokenizer (Tokenizer): Fitted tokenizer
        texts (list[str]): Text data
        percentile (int): Percentile to use for max length

    Returns:
        int: Recommended maximum sequence length
    """
    sequences = tokenizer.texts_to_sequences(texts)
    lengths = [len(seq) for seq in sequences]

    print(f"    Min length:  {min(lengths)}")
    print(f"    Max length:  {max(lengths)}")
    print(f"    Mean length: {np.mean(lengths):.1f}")
    print(f"    Median:      {np.median(lengths):.1f}")
    print(f"    {percentile}th percentile: {np.percentile(lengths, percentile):.0f}")

    optimal_len = int(np.percentile(lengths, percentile))
    return optimal_len


# ─────────────────────────────────────────────
# 4. FULL PREPROCESSING PIPELINE
# ─────────────────────────────────────────────
def preprocess_data(train_chats, val_chats, train_titles, val_titles):
    """
    Full preprocessing pipeline:
      1. Clean all texts
      2. Add <start>/<end> tokens to titles
      3. Fit encoder and decoder tokenizers
      4. Compute optimal sequence lengths
      5. Convert to padded integer sequences
      6. Build decoder input and decoder target arrays

    Args:
        train_chats, val_chats: Raw conversation texts
        train_titles, val_titles: Raw title texts

    Returns:
        dict: Contains all processed data, tokenizers, and metadata
    """
    print("=" * 60)
    print("STEP 2: Preprocessing Data")
    print("=" * 60)

    # ── Step 2a: Clean texts ──
    print("\n  Cleaning texts...")
    train_chats_clean = [clean_text(c) for c in train_chats]
    val_chats_clean = [clean_text(c) for c in val_chats]
    train_titles_clean = [clean_text(t) for t in train_titles]
    val_titles_clean = [clean_text(t) for t in val_titles]

    # ── Step 2b: Add decoder tokens to titles ──
    # The decoder input gets:  <start> finding a restaurant
    # The decoder target gets: finding a restaurant <end>
    train_titles_with_tokens = [add_decoder_tokens(t) for t in train_titles_clean]
    val_titles_with_tokens = [add_decoder_tokens(t) for t in val_titles_clean]

    print(f"  Example cleaned chat:  {train_chats_clean[0][:100]}...")
    print(f"  Example title w/tokens: {train_titles_with_tokens[0]}")

    # ── Step 2c: Fit tokenizers ──
    print("\n  Fitting encoder tokenizer (on chats)...")
    encoder_tokenizer = build_tokenizer(
        train_chats_clean, config.ENCODER_VOCAB_SIZE
    )

    print("  Fitting decoder tokenizer (on titles with tokens)...")
    decoder_tokenizer = build_tokenizer(
        train_titles_with_tokens, config.DECODER_VOCAB_SIZE
    )

    # Get actual vocabulary sizes (may be smaller than max if data is small)
    encoder_vocab_size = min(
        len(encoder_tokenizer.word_index) + 1, config.ENCODER_VOCAB_SIZE
    )
    decoder_vocab_size = min(
        len(decoder_tokenizer.word_index) + 1, config.DECODER_VOCAB_SIZE
    )
    print(f"  Encoder vocab size: {encoder_vocab_size}")
    print(f"  Decoder vocab size: {decoder_vocab_size}")

    # ── Step 2d: Compute optimal sequence lengths ──
    print("\n  Computing encoder (chat) sequence lengths:")
    max_encoder_len = compute_sequence_lengths(
        encoder_tokenizer,
        train_chats_clean,
        config.SEQ_LENGTH_PERCENTILE,
    )
    # Cap at the configured maximum
    max_encoder_len = min(max_encoder_len, config.MAX_ENCODER_SEQ_LEN)
    print(f"    -> Using max encoder length: {max_encoder_len}")

    print("\n  Computing decoder (title) sequence lengths:")
    max_decoder_len = compute_sequence_lengths(
        decoder_tokenizer,
        train_titles_with_tokens,
        config.SEQ_LENGTH_PERCENTILE,
    )
    max_decoder_len = min(max_decoder_len, config.MAX_DECODER_SEQ_LEN)
    print(f"    -> Using max decoder length: {max_decoder_len}")

    # ── Step 2e: Convert to padded sequences ──
    print("\n  Converting texts to padded sequences...")

    # Encoder inputs: padded chat sequences
    train_encoder_input = texts_to_padded(
        encoder_tokenizer, train_chats_clean, max_encoder_len
    )
    val_encoder_input = texts_to_padded(
        encoder_tokenizer, val_chats_clean, max_encoder_len
    )

    # Decoder: we need FULL tokenized title (with both <start> and <end>)
    train_decoder_full = texts_to_padded(
        decoder_tokenizer, train_titles_with_tokens, max_decoder_len
    )
    val_decoder_full = texts_to_padded(
        decoder_tokenizer, val_titles_with_tokens, max_decoder_len
    )

    # Decoder INPUT  = everything except the last token  → <start> word1 word2 ...
    # Decoder TARGET = everything except the first token → word1 word2 ... <end>
    train_decoder_input = train_decoder_full[:, :-1]
    train_decoder_target = train_decoder_full[:, 1:]

    val_decoder_input = val_decoder_full[:, :-1]
    val_decoder_target = val_decoder_full[:, 1:]

    print(f"\n  Shapes:")
    print(f"    train_encoder_input:  {train_encoder_input.shape}")
    print(f"    train_decoder_input:  {train_decoder_input.shape}")
    print(f"    train_decoder_target: {train_decoder_target.shape}")
    print(f"    val_encoder_input:    {val_encoder_input.shape}")
    print(f"    val_decoder_input:    {val_decoder_input.shape}")
    print(f"    val_decoder_target:   {val_decoder_target.shape}")
    print()

    # ── Return everything as a dictionary ──
    return {
        # Processed sequences
        "train_encoder_input": train_encoder_input,
        "train_decoder_input": train_decoder_input,
        "train_decoder_target": train_decoder_target,
        "val_encoder_input": val_encoder_input,
        "val_decoder_input": val_decoder_input,
        "val_decoder_target": val_decoder_target,
        # Tokenizers
        "encoder_tokenizer": encoder_tokenizer,
        "decoder_tokenizer": decoder_tokenizer,
        # Metadata
        "encoder_vocab_size": encoder_vocab_size,
        "decoder_vocab_size": decoder_vocab_size,
        "max_encoder_len": max_encoder_len,
        "max_decoder_len": max_decoder_len,
        # Clean texts (for evaluation)
        "val_titles_clean": val_titles_clean,
    }


def texts_to_padded(tokenizer, texts, max_len):
    """
    Convert a list of texts to a padded numpy array of integer sequences.

    Args:
        tokenizer (Tokenizer): Fitted tokenizer
        texts (list[str]): Input texts
        max_len (int): Maximum sequence length (truncate/pad to this)

    Returns:
        np.ndarray: Shape (num_samples, max_len), dtype int32
    """
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")
    return padded


# ─────────────────────────────────────────────
# 5. SAVE / LOAD TOKENIZERS
# ─────────────────────────────────────────────
def save_tokenizers(encoder_tokenizer, decoder_tokenizer):
    """Save both tokenizers to disk as pickle files."""
    enc_path = os.path.join(config.SAVED_MODELS_DIR, "encoder_tokenizer.pkl")
    dec_path = os.path.join(config.SAVED_MODELS_DIR, "decoder_tokenizer.pkl")

    with open(enc_path, "wb") as f:
        pickle.dump(encoder_tokenizer, f)
    with open(dec_path, "wb") as f:
        pickle.dump(decoder_tokenizer, f)

    print(f"  Tokenizers saved to: {config.SAVED_MODELS_DIR}")


def load_tokenizers():
    """Load both tokenizers from disk."""
    enc_path = os.path.join(config.SAVED_MODELS_DIR, "encoder_tokenizer.pkl")
    dec_path = os.path.join(config.SAVED_MODELS_DIR, "decoder_tokenizer.pkl")

    with open(enc_path, "rb") as f:
        encoder_tokenizer = pickle.load(f)
    with open(dec_path, "rb") as f:
        decoder_tokenizer = pickle.load(f)

    return encoder_tokenizer, decoder_tokenizer
