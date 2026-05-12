"""manual.py — Run inference on custom text.

Prereqs:
  1) Train first: `py main.py`
  2) Ensure `saved_models/` contains:
	   - encoder.weights.h5
	   - decoder.weights.h5
	   - encoder_tokenizer.pkl
	   - decoder_tokenizer.pkl
"""

import tensorflow as tf

import config
from inference import greedy_decode
from model import Encoder, Decoder
from preprocessing import load_tokenizers
from train import load_model_weights


def main():
	# Load tokenizers
	enc_tok, dec_tok = load_tokenizers()

	# Recreate model with vocab sizes consistent with the tokenizers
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

	# Build model variables (required before loading weights)
	max_encoder_len = config.MAX_ENCODER_SEQ_LEN
	dummy_encoder_input = tf.zeros((1, max_encoder_len), dtype=tf.int32)
	enc_out, h, c = encoder(dummy_encoder_input, training=False)
	dummy_decoder_input = tf.zeros((1, 1), dtype=tf.int32)
	_ = decoder(dummy_decoder_input, enc_out, [h, c], training=False)

	# Load trained weights
	encoder, decoder = load_model_weights(encoder, decoder)

	# Run inference
	text = "I want to go on a trip to pyramids with my friend Ayham"
	title = greedy_decode(
		encoder,
		decoder,
		enc_tok,
		dec_tok,
		text,
		max_encoder_len=max_encoder_len,
	)
	print(title)


if __name__ == "__main__":
	main()