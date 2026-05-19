"""
model.py — Seq2Seq Encoder-Decoder with Stacked Bidirectional LSTM & Bahdanau Attention
=========================================================================================
Architecture:
  Encoder:  Embedding → Stacked Bidirectional LSTM → LayerNorm → (encoder_outputs, h, c)
  Attention: Bahdanau (additive) attention mechanism with padding mask
  Decoder:  Embedding → LSTM → Attention → Dense (vocab logits)

Key features for article → title generation:
  - 2-layer stacked BiLSTM encoder captures deeper article representations
  - Layer Normalization for stable training with long sequences
  - Projection layer to align BiLSTM output dim with decoder LSTM dim
  - Pre-trained GloVe embeddings (optional) for better word representations
  - Attention masking to ignore padding tokens
"""

import tensorflow as tf
import config


# ═══════════════════════════════════════════════════
# ENCODER (Stacked Bidirectional LSTM)
# ═══════════════════════════════════════════════════
class Encoder(tf.keras.Model):
    """
    Encoder: Converts article text into a rich sequence representation.

    Architecture:
        Input (batch, max_encoder_len)
          → Embedding (batch, max_encoder_len, embedding_dim)
          → BiLSTM Layer 1 (batch, max_encoder_len, lstm_units)
          → [Optional] LayerNorm
          → BiLSTM Layer 2 (batch, max_encoder_len, lstm_units)
          → [Optional] LayerNorm
          → Returns encoder_outputs + combined final states

    The stacked BiLSTM processes the sequence through multiple layers:
      - Layer 1 captures local/surface patterns
      - Layer 2 captures higher-level/abstract patterns
      - Both layers are bidirectional (forward + backward)

    Returns:
      1. encoder_outputs: Hidden state at EVERY timestep → used by Attention
      2. state_h: Combined final hidden state → initializes the decoder LSTM
      3. state_c: Combined final cell state  → initializes the decoder LSTM
    """

    def __init__(self, vocab_size, embedding_dim, lstm_units, dropout_rate,
                 num_layers=1, use_layer_norm=False, embedding_matrix=None):
        super(Encoder, self).__init__()

        self.lstm_units = lstm_units
        self.num_layers = num_layers
        self.use_bidirectional = config.USE_BIDIRECTIONAL
        self.use_layer_norm = use_layer_norm

        # Embedding layer: maps word indices → dense vectors
        # If embedding_matrix is provided, initialize with pre-trained GloVe vectors
        if embedding_matrix is not None:
            self.embedding = tf.keras.layers.Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                embeddings_initializer=tf.keras.initializers.Constant(embedding_matrix),
                mask_zero=True,
                trainable=True,  # Fine-tune the pre-trained embeddings
                name="encoder_embedding",
            )
        else:
            self.embedding = tf.keras.layers.Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                mask_zero=True,
                name="encoder_embedding",
            )

        # Build stacked LSTM layers
        self.lstm_layers = []
        self.layer_norms = []

        for i in range(num_layers):
            if self.use_bidirectional:
                lstm = tf.keras.layers.Bidirectional(
                    tf.keras.layers.LSTM(
                        lstm_units // 2,
                        return_sequences=True,
                        return_state=True,
                        dropout=dropout_rate,
                        recurrent_dropout=0.0,
                        name=f"encoder_lstm_{i}",
                    ),
                    name=f"encoder_bilstm_{i}",
                )
            else:
                lstm = tf.keras.layers.LSTM(
                    lstm_units,
                    return_sequences=True,
                    return_state=True,
                    dropout=dropout_rate,
                    recurrent_dropout=0.0,
                    name=f"encoder_lstm_{i}",
                )
            self.lstm_layers.append(lstm)

            # Add LayerNorm after each LSTM layer
            if use_layer_norm:
                self.layer_norms.append(
                    tf.keras.layers.LayerNormalization(name=f"encoder_ln_{i}")
                )

    def call(self, inputs, training=False):
        """
        Forward pass through stacked BiLSTM encoder.

        Args:
            inputs: (batch_size, max_encoder_len) — integer token IDs
            training: bool — enables dropout during training

        Returns:
            encoder_outputs: (batch_size, max_encoder_len, lstm_units)
            state_h: (batch_size, lstm_units) — final hidden state
            state_c: (batch_size, lstm_units) — final cell state
        """
        # Shape: (batch, seq_len) → (batch, seq_len, embedding_dim)
        x = self.embedding(inputs)

        # Pass through each LSTM layer
        state_h = None
        state_c = None

        for i in range(self.num_layers):
            if self.use_bidirectional:
                outputs, fwd_h, fwd_c, bwd_h, bwd_c = self.lstm_layers[i](
                    x, training=training
                )
                state_h = tf.concat([fwd_h, bwd_h], axis=-1)
                state_c = tf.concat([fwd_c, bwd_c], axis=-1)
            else:
                outputs, state_h, state_c = self.lstm_layers[i](
                    x, training=training
                )

            # Apply LayerNorm if configured
            if self.use_layer_norm and i < len(self.layer_norms):
                outputs = self.layer_norms[i](outputs)

            # Feed output of layer i as input to layer i+1
            x = outputs

        return outputs, state_h, state_c


# ═══════════════════════════════════════════════════
# BAHDANAU ATTENTION
# ═══════════════════════════════════════════════════
class BahdanauAttention(tf.keras.layers.Layer):
    """
    Bahdanau (Additive) Attention Mechanism.

    At each decoder timestep, this layer computes:
      1. A score for each encoder timestep (how relevant is it?)
      2. Softmax over scores → attention weights (probabilities)
      3. Weighted sum of encoder outputs → context vector

    The formulas:
      score(s_t, h_i) = V · tanh(W1 · s_t + W2 · h_i)
      attention_weights = softmax(scores)
      context_vector = sum(attention_weights * encoder_outputs)

    Where:
      s_t  = decoder hidden state at time t
      h_i  = encoder output at position i
      W1, W2, V = learnable weight matrices
    """

    def __init__(self, units):
        super(BahdanauAttention, self).__init__()

        # W1 projects the decoder state
        self.W1 = tf.keras.layers.Dense(units, name="attention_W1")
        # W2 projects the encoder outputs
        self.W2 = tf.keras.layers.Dense(units, name="attention_W2")
        # V produces the final scalar score
        self.V = tf.keras.layers.Dense(1, name="attention_V")

    def call(self, decoder_hidden, encoder_outputs, encoder_padding_mask=None):
        """
        Compute attention context vector and weights.

        Args:
            decoder_hidden: (batch_size, lstm_units) — current decoder state
            encoder_outputs: (batch_size, max_encoder_len, lstm_units)

        Returns:
            context_vector: (batch_size, lstm_units) — weighted encoder info
            attention_weights: (batch_size, max_encoder_len, 1) — weights
        """
        # Expand decoder_hidden to match encoder_outputs dimensions
        # (batch, lstm_units) → (batch, 1, lstm_units)
        decoder_hidden_expanded = tf.expand_dims(decoder_hidden, axis=1)

        # Compute alignment scores
        # W1(decoder) → (batch, 1, units)
        # W2(encoder) → (batch, max_encoder_len, units)
        # Sum + tanh   → (batch, max_encoder_len, units)
        # V(.)         → (batch, max_encoder_len, 1)
        score = self.V(
            tf.nn.tanh(
                self.W1(decoder_hidden_expanded) + self.W2(encoder_outputs)
            )
        )

        # If provided, mask out padded encoder positions so the decoder
        # cannot attend to padding tokens.
        # encoder_padding_mask: (batch, seq_len) where 1.0 = real token, 0.0 = pad
        if encoder_padding_mask is not None:
            mask = tf.cast(encoder_padding_mask, dtype=score.dtype)
            mask = tf.expand_dims(mask, axis=-1)  # (batch, seq_len, 1)
            score = score + (1.0 - mask) * tf.constant(-1e9, dtype=score.dtype)

        # Softmax over the encoder timesteps → attention weights
        # Shape: (batch, max_encoder_len, 1)
        attention_weights = tf.nn.softmax(score, axis=1)

        # Weighted sum of encoder outputs
        # (batch, max_encoder_len, 1) * (batch, max_encoder_len, lstm_units)
        # → sum over axis=1 → (batch, lstm_units)
        context_vector = tf.reduce_sum(attention_weights * encoder_outputs, axis=1)

        return context_vector, attention_weights


# ═══════════════════════════════════════════════════
# DECODER (single timestep)
# ═══════════════════════════════════════════════════
class Decoder(tf.keras.Model):
    """
    Decoder: Generates the output title one token at a time.

    At each timestep:
      1. Embed the input token
      2. Compute attention context from encoder outputs
      3. Concatenate embedding + context → feed into LSTM
      4. Project LSTM output to vocabulary → logits

    Architecture per timestep:
        Input token (batch, 1)
          → Embedding (batch, 1, embedding_dim)
          → Concat with context_vector → (batch, 1, embedding_dim + lstm_units)
          → LSTM → (batch, 1, lstm_units)
          → Dense → (batch, decoder_vocab_size) [logits]
    """

    def __init__(self, vocab_size, embedding_dim, lstm_units, dropout_rate,
                 use_layer_norm=False, embedding_matrix=None):
        super(Decoder, self).__init__()

        self.lstm_units = lstm_units
        self.use_layer_norm = use_layer_norm

        # Embedding for decoder tokens (optionally pre-trained)
        if embedding_matrix is not None:
            self.embedding = tf.keras.layers.Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                embeddings_initializer=tf.keras.initializers.Constant(embedding_matrix),
                mask_zero=True,
                trainable=True,
                name="decoder_embedding",
            )
        else:
            self.embedding = tf.keras.layers.Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                mask_zero=True,
                name="decoder_embedding",
            )

        # LSTM cell: processes one timestep at a time
        self.lstm = tf.keras.layers.LSTM(
            lstm_units,
            return_sequences=True,
            return_state=True,
            dropout=dropout_rate,
            recurrent_dropout=0.0,
            name="decoder_lstm",
        )

        # Optional Layer Normalization
        if use_layer_norm:
            self.layer_norm = tf.keras.layers.LayerNormalization(name="decoder_ln")

        # Attention mechanism
        self.attention = BahdanauAttention(lstm_units)

        # Output projection: maps LSTM output to vocabulary logits
        self.fc = tf.keras.layers.Dense(vocab_size, name="output_projection")

    def call(self, inputs, encoder_outputs, state, training=False, encoder_padding_mask=None):
        """
        Single-timestep forward pass.

        Args:
            inputs: (batch_size, 1) — current input token
            encoder_outputs: (batch_size, max_encoder_len, lstm_units)
            state: [state_h, state_c] — previous LSTM states
            training: bool — enables dropout

        Returns:
            logits: (batch_size, vocab_size) — prediction scores
            state_h: (batch_size, lstm_units) — updated hidden state
            state_c: (batch_size, lstm_units) — updated cell state
            attention_weights: (batch_size, max_encoder_len, 1)
        """
        state_h, state_c = state

        # Step 1: Embed the input token
        # (batch, 1) → (batch, 1, embedding_dim)
        x = self.embedding(inputs)

        # Step 2: Compute attention context vector
        # Uses the PREVIOUS decoder hidden state and all encoder outputs
        context_vector, attention_weights = self.attention(
            state_h, encoder_outputs, encoder_padding_mask=encoder_padding_mask
        )

        # Step 3: Concatenate embedding with context vector
        # context_vector: (batch, lstm_units) → expand → (batch, 1, lstm_units)
        context_expanded = tf.expand_dims(context_vector, axis=1)
        # x: (batch, 1, embedding_dim + lstm_units)
        x = tf.concat([x, context_expanded], axis=-1)

        # Step 4: Pass through LSTM
        # x → (batch, 1, lstm_units), new states
        lstm_output, state_h, state_c = self.lstm(
            x, initial_state=[state_h, state_c], training=training
        )

        # Optional Layer Normalization
        if self.use_layer_norm:
            lstm_output = self.layer_norm(lstm_output)

        # Step 5: Project to vocabulary
        # (batch, 1, lstm_units) → squeeze → (batch, lstm_units) → (batch, vocab_size)
        output = tf.squeeze(lstm_output, axis=1)
        logits = self.fc(output)

        return logits, state_h, state_c, attention_weights


# ═══════════════════════════════════════════════════
# MODEL SUMMARY HELPER
# ═══════════════════════════════════════════════════
def build_and_summarize_model(encoder_vocab_size, decoder_vocab_size, max_encoder_len,
                              encoder_embedding_matrix=None, decoder_embedding_matrix=None):
    """
    Build encoder and decoder, run a dummy forward pass, and print summaries.

    Args:
        encoder_vocab_size: Size of encoder vocabulary
        decoder_vocab_size: Size of decoder vocabulary
        max_encoder_len: Maximum encoder sequence length
        encoder_embedding_matrix: Optional pre-trained embedding matrix for encoder
        decoder_embedding_matrix: Optional pre-trained embedding matrix for decoder

    Returns:
        encoder (Encoder), decoder (Decoder)
    """
    print("=" * 60)
    print("STEP 3: Building Model")
    print("=" * 60)

    encoder = Encoder(
        vocab_size=encoder_vocab_size,
        embedding_dim=config.EMBEDDING_DIM,
        lstm_units=config.LSTM_UNITS,
        dropout_rate=config.DROPOUT_RATE,
        num_layers=config.ENCODER_NUM_LAYERS,
        use_layer_norm=config.USE_LAYER_NORM,
        embedding_matrix=encoder_embedding_matrix,
    )
    decoder = Decoder(
        vocab_size=decoder_vocab_size,
        embedding_dim=config.EMBEDDING_DIM,
        lstm_units=config.LSTM_UNITS,
        dropout_rate=config.DROPOUT_RATE,
        use_layer_norm=config.USE_LAYER_NORM,
        embedding_matrix=decoder_embedding_matrix,
    )

    # Dummy forward pass to build the models (required for .summary())
    # Use non-zero tokens so attention masking (if enabled) has valid positions.
    dummy_encoder_input = tf.ones((1, max_encoder_len), dtype=tf.int32)
    enc_out, enc_h, enc_c = encoder(dummy_encoder_input)

    dummy_decoder_input = tf.zeros((1, 1), dtype=tf.int32)
    decoder(dummy_decoder_input, enc_out, [enc_h, enc_c])

    print("\n-- Encoder Summary --")
    encoder.summary()
    print("\n-- Decoder Summary --")
    decoder.summary()

    # Print architecture details
    bi_str = "Bidirectional" if config.USE_BIDIRECTIONAL else "Unidirectional"
    glove_str = "GloVe" if encoder_embedding_matrix is not None else "Random"
    print(f"\n-- Architecture Details --")
    print(f"  Encoder type:           {config.ENCODER_NUM_LAYERS}-layer {bi_str} LSTM")
    print(f"  Embedding init:         {glove_str}")
    print(f"  Layer Normalization:    {'Yes' if config.USE_LAYER_NORM else 'No'}")
    print(f"  Encoder input:          (batch, {max_encoder_len})")
    print(f"  Encoder embedding:      (batch, {max_encoder_len}, {config.EMBEDDING_DIM})")
    print(f"  Encoder LSTM outputs:   (batch, {max_encoder_len}, {config.LSTM_UNITS})")
    print(f"  Encoder final state_h:  (batch, {config.LSTM_UNITS})")
    print(f"  Decoder input (1 step): (batch, 1)")
    print(f"  Decoder embedding:      (batch, 1, {config.EMBEDDING_DIM})")
    print(f"  Context vector:         (batch, {config.LSTM_UNITS})")
    print(f"  Decoder LSTM input:     (batch, 1, {config.EMBEDDING_DIM + config.LSTM_UNITS})")
    print(f"  Decoder LSTM output:    (batch, 1, {config.LSTM_UNITS})")
    print(f"  Output logits:          (batch, {decoder_vocab_size})")
    print()

    return encoder, decoder
