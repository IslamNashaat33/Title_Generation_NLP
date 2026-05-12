"""
embeddings.py — Pre-trained GloVe Embedding Loader
====================================================
Loads GloVe vectors from a text file and builds an embedding matrix
aligned with the tokenizer's word index.

GloVe (Global Vectors for Word Representation):
  Pre-trained word vectors trained on large corpora (Wikipedia, Common Crawl).
  Using pre-trained embeddings gives the model strong word representations
  from the start, instead of learning them from scratch on our small dataset.
"""

import os
import numpy as np
import config


def load_glove_embeddings(glove_path, word_index, embedding_dim, vocab_size):
    """
    Load GloVe vectors and create an embedding matrix for a tokenizer vocabulary.

    For each word in the tokenizer's vocabulary:
      - If found in GloVe → use the pre-trained vector
      - If not found → use small random values (Xavier-like initialization)

    Args:
        glove_path (str): Path to the GloVe .txt file
        word_index (dict): Tokenizer's word_index (word → integer ID)
        embedding_dim (int): Dimensionality of GloVe vectors (must match file)
        vocab_size (int): Maximum vocabulary size

    Returns:
        np.ndarray: Embedding matrix of shape (vocab_size, embedding_dim)
        None if the GloVe file doesn't exist
    """
    if not os.path.exists(glove_path):
        print(f"  WARNING: GloVe file not found at {glove_path}")
        print(f"  Training embeddings from scratch.")
        return None

    print(f"  Loading GloVe vectors from {os.path.basename(glove_path)}...")

    # Step 1: Load all GloVe vectors into a dictionary
    embeddings_index = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            try:
                coefs = np.asarray(values[1:], dtype="float32")
                if len(coefs) == embedding_dim:
                    embeddings_index[word] = coefs
            except ValueError:
                # Skip malformed lines
                continue

    print(f"  Loaded {len(embeddings_index):,} GloVe word vectors.")

    # Step 2: Build embedding matrix aligned with tokenizer vocabulary
    # Index 0 is reserved for padding (zero vector)
    embedding_matrix = np.zeros((vocab_size, embedding_dim), dtype="float32")

    found = 0
    not_found = 0
    for word, idx in word_index.items():
        if idx >= vocab_size:
            continue
        vector = embeddings_index.get(word)
        if vector is not None:
            embedding_matrix[idx] = vector
            found += 1
        else:
            # Xavier-like random initialization for OOV words
            embedding_matrix[idx] = np.random.uniform(
                -0.05, 0.05, embedding_dim
            ).astype("float32")
            not_found += 1

    total = found + not_found
    coverage = 100 * found / max(total, 1)
    print(f"  GloVe coverage: {found}/{total} words ({coverage:.1f}%)")
    print(f"  Words not in GloVe (random init): {not_found}")

    return embedding_matrix
