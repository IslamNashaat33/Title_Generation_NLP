"""
config.py — Central Configuration
==================================
All hyperparameters, file paths, and special tokens are defined here.
Change values in this single file to tune the entire pipeline.

Adapted for Medium Articles dataset (article text → title generation).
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
# Path to the Medium Articles CSV file (relative to BASE_DIR)
DATASET_CSV = os.path.join(BASE_DIR, "medium_articles.csv", "medium_articles.csv")
MAX_SAMPLES = 30_000            # Colab free tier safe (increase to 50K on Pro)
VALIDATION_SPLIT = 0.1          # 10% for validation
RANDOM_SEED = 42

# ─────────────────────────────────────────────
# Tag Augmentation
# ─────────────────────────────────────────────
# Prepend article tags to text as a topic signal for the encoder.
# e.g., "[machine-learning, python] Article body here..."
USE_TAGS = True

# ─────────────────────────────────────────────
# Data Filtering
# ─────────────────────────────────────────────
MIN_TEXT_WORDS = 50             # Skip articles shorter than this
MIN_TITLE_WORDS = 2            # Skip titles shorter than this
MAX_TITLE_WORDS = 25           # Skip extremely long titles (likely not titles)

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
ENCODER_VOCAB_SIZE = 25_000     # Larger vocab for diverse article text
DECODER_VOCAB_SIZE = 12_000     # Richer title vocabulary than chat summaries

# ─────────────────────────────────────────────
# Sequence Lengths (computed dynamically, these are fallback maximums)
# ─────────────────────────────────────────────
MAX_ENCODER_SEQ_LEN = 300       # First N tokens of article (intro/thesis)
MAX_DECODER_SEQ_LEN = 25        # Medium titles are typically 5-15 words
SEQ_LENGTH_PERCENTILE = 90      # 90th percentile — good balance of coverage vs speed

# ─────────────────────────────────────────────
# Pre-trained Embeddings (GloVe)
# ─────────────────────────────────────────────
USE_PRETRAINED_EMBEDDINGS = True
GLOVE_PATH = os.path.join(BASE_DIR, "glove.6B.200d.txt")
GLOVE_DIM = 200                 # Must match file dimension

# ─────────────────────────────────────────────
# Model Architecture
# ─────────────────────────────────────────────
EMBEDDING_DIM = 200             # Match GloVe 200d for full utilization
LSTM_UNITS = 384                # Balance of capacity vs Colab memory
USE_BIDIRECTIONAL = True        # Bidirectional encoder LSTM
ENCODER_NUM_LAYERS = 2          # Stacked BiLSTM layers in encoder
DROPOUT_RATE = 0.35             # Slightly more regularization for larger model
USE_LAYER_NORM = True           # Layer normalization for stable training

# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────
BATCH_SIZE = 64                 # Colab T4 memory limit
EPOCHS = 20                     # More epochs for larger dataset
LEARNING_RATE = 1e-3            # Initial LR — will be reduced on plateau
WARMUP_EPOCHS = 2               # Linear warmup before full LR
LR_PATIENCE = 2                 # Reduce LR after 2 epochs of no improvement
LR_DECAY_FACTOR = 0.5           # Halve LR on plateau
LR_MIN = 1e-6                   # Minimum learning rate floor
EARLY_STOPPING_PATIENCE = 4     # Stop if no improvement for 4 epochs
LABEL_SMOOTHING = 0.1           # Soften one-hot targets for better generalization

# Scheduled Sampling (gradually reduce teacher forcing)
USE_SCHEDULED_SAMPLING = True
SCHEDULED_SAMPLING_START = 1.0  # Start with 100% teacher forcing
SCHEDULED_SAMPLING_DECAY = 0.05 # Reduce by 5% per epoch

# ─────────────────────────────────────────────
# Inference / Decoding
# ─────────────────────────────────────────────
MAX_TITLE_LENGTH = 20           # Maximum tokens in a generated title
BEAM_WIDTH = 5                  # Beam search width (1 = greedy)
LENGTH_PENALTY_ALPHA = 0.6      # Length normalization exponent for beam search
