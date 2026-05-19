"""
config.py — Central Configuration
==================================
All hyperparameters, file paths, and special tokens are defined here.
Change values in this single file to tune the entire pipeline.
"""

import os

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

# Ensure the output directory exists
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────
DATASET_NAME = "krishna8421/chats_with_title"
VALIDATION_SPLIT = 0.1          # 10% for validation
RANDOM_SEED = 42

# ─────────────────────────────────────────────
# Special Tokens
# ─────────────────────────────────────────────
# NOTE:
# Keras Tokenizer's default `filters` strips '<' and '>' from normal text.
# That means tokens like "<start>" become "start" in the fitted vocabulary,
# which breaks inference if we look up "<start>" later.
#
# To keep training/inference consistent (and compatible with existing tokenizers
# already saved under `saved_models/`), we use plain tokens here.
START_TOKEN = "start"
END_TOKEN = "end"
OOV_TOKEN = "<oov>"             # Out-of-vocabulary placeholder

# ─────────────────────────────────────────────
# Tokenizer
# ─────────────────────────────────────────────
ENCODER_VOCAB_SIZE = 10_000     # Max words in encoder (chat) vocabulary
DECODER_VOCAB_SIZE = 6_000      # Max words in decoder (title) vocabulary

# ─────────────────────────────────────────────
# Sequence Lengths (computed dynamically, these are fallback maximums)
# ─────────────────────────────────────────────
MAX_ENCODER_SEQ_LEN = 600       # Raised to capture more conversation context
MAX_DECODER_SEQ_LEN = 30        # Will be overridden by percentile
SEQ_LENGTH_PERCENTILE = 90      # 90th percentile — good balance of coverage vs speed

# ─────────────────────────────────────────────
# Pre-trained Embeddings (GloVe)
# ─────────────────────────────────────────────
USE_PRETRAINED_EMBEDDINGS = True
GLOVE_PATH = os.path.join(BASE_DIR, "glove.6B.200d.txt")
GLOVE_DIM = 100                 # Must match file; EMBEDDING_DIM set to this

# ─────────────────────────────────────────────
# Model Architecture
# ─────────────────────────────────────────────
EMBEDDING_DIM = 128             # Word embedding size (CPU-friendly)
LSTM_UNITS = 256                # Hidden size (BiLSTM uses 128 per direction)
USE_BIDIRECTIONAL = True        # Bidirectional encoder LSTM
DROPOUT_RATE = 0.3              # Dropout for regularization

# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────
BATCH_SIZE = 64                 # Larger batches = fewer steps per epoch
EPOCHS = 5                     # Good balance with LR scheduling
LEARNING_RATE = 1e-3            # Initial LR — will be reduced on plateau
LR_PATIENCE = 2                 # Reduce LR after 2 epochs of no improvement
LR_DECAY_FACTOR = 0.5           # Halve LR on plateau
LR_MIN = 1e-6                   # Minimum learning rate floor
EARLY_STOPPING_PATIENCE = 5     # Stop if no improvement for 5 epochs
LABEL_SMOOTHING = 0.1           # Soften one-hot targets for better generalization

# ─────────────────────────────────────────────
# Inference / Decoding
# ─────────────────────────────────────────────
MAX_TITLE_LENGTH = 15           # Maximum tokens in a generated title
BEAM_WIDTH = 5                  # Beam search width (1 = greedy)
LENGTH_PENALTY_ALPHA = 0.6      # Length normalization exponent for beam search
