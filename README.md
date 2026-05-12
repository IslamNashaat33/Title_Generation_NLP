# Seq2Seq Title Generation (TensorFlow)

This project trains a Seq2Seq (Encoder/Decoder LSTM + Bahdanau attention) model to generate a short title from a chat conversation.

## 1) Setup (Windows / PowerShell)

From the repo folder:

```powershell
# Create a virtual environment
py -m venv .venv

# Activate it
.\.venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

Notes:
- First run will download the dataset from Hugging Face (`krishna8421/chats_with_title`).
- Training will be much faster on a GPU, but CPU works.

Optional: GloVe embeddings
- Download a GloVe file (e.g., `glove.6B.200d.txt`) and place it in the repo root.
- If the file is missing, the model will train embeddings from scratch.
- Ensure `GLOVE_DIM` in `config.py` matches the file dimension.

## 2) Train + Evaluate + Sample Predictions (one command)

Run the full end-to-end pipeline:

```powershell
python main.py
```

What this does:
- Loads dataset
- Preprocesses text + builds tokenizers
- Builds encoder/decoder
- Trains with teacher forcing + early stopping
- Evaluates with BLEU/ROUGE
- Prints a few generated examples

Artifacts written to the `saved_models/` folder:
- `encoder.weights.h5` and `decoder.weights.h5` (Keras weights)
- `encoder_tokenizer.pkl` and `decoder_tokenizer.pkl`

## 3) Inference on Your Own Text (after training)

There isn’t a dedicated CLI script in this repo yet, but you can generate a title from a Python REPL.

```powershell
python
```

```python
import config
from preprocessing import load_tokenizers
from model import Encoder, Decoder
from train import load_model_weights
from inference import greedy_decode

# Load tokenizers
enc_tok, dec_tok = load_tokenizers()

# Recreate model with the same vocab sizes used in training
encoder_vocab_size = min(len(enc_tok.word_index) + 1, config.ENCODER_VOCAB_SIZE)
decoder_vocab_size = min(len(dec_tok.word_index) + 1, config.DECODER_VOCAB_SIZE)

encoder = Encoder(
    vocab_size=encoder_vocab_size,
    embedding_dim=config.EMBEDDING_DIM,
    lstm_units=config.LSTM_UNITS,
    dropout_rate=config.DROPOUT_RATE,
)
decoder = Decoder(
    vocab_size=decoder_vocab_size,
    embedding_dim=config.EMBEDDING_DIM,
    lstm_units=config.LSTM_UNITS,
    dropout_rate=config.DROPOUT_RATE,
)

# Build weights (run one dummy forward pass)
import tensorflow as tf
_dummy_x = tf.zeros((1, config.MAX_ENCODER_SEQ_LEN), dtype=tf.int32)
enc_out, h, c = encoder(_dummy_x, training=False)
_dummy_y = tf.zeros((1, 1), dtype=tf.int32)
_ = decoder(_dummy_y, enc_out, [h, c], training=False)

# Load trained checkpoint weights
encoder, decoder = load_model_weights(encoder, decoder)

# Generate a title
text = "i want to find a cheap italian restaurant near the station"
print(greedy_decode(encoder, decoder, enc_tok, dec_tok, text, max_encoder_len=config.MAX_ENCODER_SEQ_LEN))
```

## 4) Tuning

All hyperparameters and paths are in `config.py` (batch size, epochs, vocab size, etc.).
