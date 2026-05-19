"""
train.py — Training Loop with Teacher Forcing, LR Warmup, Scheduled Sampling & Label Smoothing
================================================================================================
Custom training loop using tf.GradientTape for step-by-step teacher forcing.

Features:
  - Label Smoothing: Softens one-hot targets (ε=0.1) for better generalization
  - Learning Rate Warmup: Linear warmup over first N epochs for stable early training
  - LR Scheduling: Reduces LR on plateau for fine-grained convergence
  - Scheduled Sampling: Gradually shifts from teacher forcing to model predictions
  - Gradient Clipping: Prevents exploding gradients in deep LSTM networks

Teacher Forcing vs Scheduled Sampling:
  Training (teacher forcing):   decoder_input[t] = ground_truth[t]
  Training (scheduled sampling): decoder_input[t] = model_prediction[t-1] (with probability p)
  Inference:                     decoder_input[t] = prediction[t-1]     (always autoregressive)
"""

import time
import os
import numpy as np
import tensorflow as tf
import config


# ═══════════════════════════════════════════════════
# LOSS FUNCTION (with padding mask + label smoothing)
# ═══════════════════════════════════════════════════

# Standard loss (used when label smoothing = 0)
loss_object = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True, reduction="none"
)

# Label smoothing constant — captured by tf.function at trace time
_LABEL_SMOOTHING = config.LABEL_SMOOTHING


def masked_loss(targets, logits):
    """
    Compute loss with padding mask and optional label smoothing.

    Label Smoothing:
      Instead of hard targets [0, 0, 1, 0, 0], use soft targets
      [ε/(V-1), ε/(V-1), 1-ε, ε/(V-1), ε/(V-1)] where ε=0.1.
      This prevents the model from becoming overconfident and
      improves generalization.

    Padding Mask:
      Tokens with ID 0 (padding) are excluded from the loss so the
      model doesn't waste capacity learning to predict padding.

    Args:
        targets: (batch_size,) — ground truth token IDs
        logits:  (batch_size, vocab_size) — predicted logits

    Returns:
        scalar: Mean loss over non-padded tokens
    """
    if _LABEL_SMOOTHING > 0:
        # Label smoothing: convert sparse targets to soft distributions
        vocab_size = tf.shape(logits)[-1]
        confidence = 1.0 - _LABEL_SMOOTHING
        low_confidence = _LABEL_SMOOTHING / tf.cast(vocab_size - 1, tf.float32)

        one_hot = tf.one_hot(tf.cast(targets, tf.int32), vocab_size)
        smooth_targets = one_hot * confidence + (1.0 - one_hot) * low_confidence

        # Cross-entropy with soft targets
        loss = tf.nn.softmax_cross_entropy_with_logits(
            labels=smooth_targets, logits=logits
        )
    else:
        # Standard sparse cross-entropy (no smoothing)
        loss = loss_object(targets, logits)

    # Create mask: 1.0 where target != 0 (non-padding), 0.0 where padding
    mask = tf.cast(targets != 0, dtype=loss.dtype)

    # Zero out loss for padding tokens
    loss *= mask

    # Average over non-padded tokens only.
    # divide_no_nan returns 0 when denominator is 0 (all-padding timesteps)
    return tf.math.divide_no_nan(tf.reduce_sum(loss), tf.reduce_sum(mask))


# ═══════════════════════════════════════════════════
# SINGLE TRAINING STEP (with scheduled sampling support)
# ═══════════════════════════════════════════════════
@tf.function
def train_step(encoder, decoder, optimizer, encoder_input, decoder_input,
               decoder_target, teacher_forcing_ratio=1.0):
    """
    One training step with teacher forcing and optional scheduled sampling.

    When teacher_forcing_ratio < 1.0, some timesteps use the model's own
    prediction as input instead of the ground truth. This reduces the gap
    between training (teacher forcing) and inference (autoregressive).

    Args:
        encoder, decoder: Model components
        optimizer: Adam optimizer
        encoder_input:  (batch, max_encoder_len)
        decoder_input:  (batch, max_decoder_len - 1) — starts with <start>
        decoder_target: (batch, max_decoder_len - 1) — ends with <end>
        teacher_forcing_ratio: float in [0, 1], probability of using ground truth

    Returns:
        batch_loss: scalar — average loss for this batch
    """
    batch_loss = 0.0
    # Number of decoder timesteps
    decoder_seq_len = decoder_input.shape[1]

    with tf.GradientTape() as tape:
        # ── Encode ──
        encoder_outputs, state_h, state_c = encoder(encoder_input, training=True)
        encoder_padding_mask = tf.cast(encoder_input != 0, tf.float32)

        # First decoder input is always <start> (ground truth)
        dec_input_t = tf.expand_dims(decoder_input[:, 0], axis=1)

        # ── Decode step by step ──
        for t in range(decoder_seq_len):
            # Forward pass through decoder for one timestep
            logits, state_h, state_c, _ = decoder(
                dec_input_t,
                encoder_outputs,
                [state_h, state_c],
                training=True,
                encoder_padding_mask=encoder_padding_mask,
            )

            # Compute loss for this timestep
            batch_loss += masked_loss(decoder_target[:, t], logits)

            # Decide next input: teacher forcing or model prediction
            if t + 1 < decoder_seq_len:
                # Generate a random number to decide teacher forcing vs sampling
                use_teacher = tf.random.uniform(()) < teacher_forcing_ratio
                if use_teacher:
                    # Teacher forcing: use ground truth
                    dec_input_t = tf.expand_dims(decoder_input[:, t + 1], axis=1)
                else:
                    # Scheduled sampling: use model's own prediction
                    predicted_id = tf.argmax(logits, axis=-1, output_type=tf.int32)
                    dec_input_t = tf.expand_dims(predicted_id, axis=1)

        # Average loss over decoder timesteps
        batch_loss = batch_loss / tf.cast(decoder_seq_len, dtype=tf.float32)

    # ── Backpropagation ──
    # Collect all trainable variables from both encoder and decoder
    variables = encoder.trainable_variables + decoder.trainable_variables
    gradients = tape.gradient(batch_loss, variables)

    # Gradient clipping to prevent exploding gradients
    gradients, _ = tf.clip_by_global_norm(gradients, 5.0)

    optimizer.apply_gradients(zip(gradients, variables))

    return batch_loss


# ═══════════════════════════════════════════════════
# VALIDATION STEP (no gradient computation)
# ═══════════════════════════════════════════════════
@tf.function
def val_step(encoder, decoder, encoder_input, decoder_input, decoder_target):
    """
    One validation step (identical to train_step but without gradients).
    Always uses teacher forcing for consistent validation metrics.

    Returns:
        batch_loss: scalar — average loss for this batch
    """
    batch_loss = 0.0
    decoder_seq_len = decoder_input.shape[1]

    # No tf.GradientTape → no gradient computation
    encoder_outputs, state_h, state_c = encoder(encoder_input, training=False)
    encoder_padding_mask = tf.cast(encoder_input != 0, tf.float32)

    for t in range(decoder_seq_len):
        dec_input_t = tf.expand_dims(decoder_input[:, t], axis=1)
        logits, state_h, state_c, _ = decoder(
            dec_input_t,
            encoder_outputs,
            [state_h, state_c],
            training=False,
            encoder_padding_mask=encoder_padding_mask,
        )
        batch_loss += masked_loss(decoder_target[:, t], logits)

    batch_loss = batch_loss / tf.cast(decoder_seq_len, dtype=tf.float32)
    return batch_loss


# ═══════════════════════════════════════════════════
# LEARNING RATE WARMUP HELPER
# ═══════════════════════════════════════════════════
def get_warmup_lr(epoch, base_lr, warmup_epochs):
    """
    Compute learning rate with linear warmup.

    During warmup (epochs 1..warmup_epochs):
      LR increases linearly from base_lr/warmup_epochs to base_lr

    After warmup:
      Returns base_lr (then plateau decay takes over)

    Args:
        epoch (int): Current epoch (1-indexed)
        base_lr (float): Target learning rate after warmup
        warmup_epochs (int): Number of warmup epochs

    Returns:
        float: Learning rate for this epoch
    """
    if warmup_epochs <= 0 or epoch > warmup_epochs:
        return base_lr
    return base_lr * (epoch / warmup_epochs)


# ═══════════════════════════════════════════════════
# FULL TRAINING LOOP
# ═══════════════════════════════════════════════════
def train_model(encoder, decoder, data):
    """
    Full training loop with:
      - Learning rate warmup
      - Scheduled sampling (gradual shift from teacher forcing)
      - LR decay on plateau
      - Early stopping

    Args:
        encoder (Encoder): Encoder model
        decoder (Decoder): Decoder model
        data (dict): Preprocessed data from preprocessing.py

    Returns:
        encoder, decoder: Trained models
    """
    print("=" * 60)
    print("STEP 4: Training Model")
    print("=" * 60)

    optimizer = tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE)

    # Create tf.data.Dataset for efficient batching
    train_dataset = tf.data.Dataset.from_tensor_slices((
        data["train_encoder_input"],
        data["train_decoder_input"],
        data["train_decoder_target"],
    )).shuffle(10000).batch(config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    val_dataset = tf.data.Dataset.from_tensor_slices((
        data["val_encoder_input"],
        data["val_decoder_input"],
        data["val_decoder_target"],
    )).batch(config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    num_train_batches = len(data["train_encoder_input"]) // config.BATCH_SIZE + 1
    num_val_batches = len(data["val_encoder_input"]) // config.BATCH_SIZE + 1

    # Print training configuration
    print(f"  Label smoothing:        {config.LABEL_SMOOTHING}")
    print(f"  Initial learning rate:  {config.LEARNING_RATE}")
    print(f"  LR warmup epochs:       {config.WARMUP_EPOCHS}")
    print(f"  LR decay factor:        {config.LR_DECAY_FACTOR} (patience: {config.LR_PATIENCE})")
    print(f"  Early stopping:         patience {config.EARLY_STOPPING_PATIENCE}")
    print(f"  Scheduled sampling:     {'ON' if config.USE_SCHEDULED_SAMPLING else 'OFF'}")
    if config.USE_SCHEDULED_SAMPLING:
        print(f"    Start TF ratio:       {config.SCHEDULED_SAMPLING_START}")
        print(f"    Decay per epoch:      {config.SCHEDULED_SAMPLING_DECAY}")
    print()

    # ── Training loop ──
    best_val_loss = float("inf")
    patience_counter = 0       # For early stopping
    lr_patience_counter = 0    # For LR reduction

    # Scheduled sampling: teacher forcing ratio starts high and decays
    tf_ratio = config.SCHEDULED_SAMPLING_START if config.USE_SCHEDULED_SAMPLING else 1.0

    for epoch in range(1, config.EPOCHS + 1):
        epoch_start = time.time()
        total_train_loss = 0.0
        total_val_loss = 0.0
        train_batch_count = 0
        val_batch_count = 0

        # ── Learning Rate Warmup ──
        if epoch <= config.WARMUP_EPOCHS:
            warmup_lr = get_warmup_lr(epoch, config.LEARNING_RATE, config.WARMUP_EPOCHS)
            optimizer.learning_rate.assign(warmup_lr)

        # ── Train ──
        for batch_idx, (enc_inp, dec_inp, dec_tgt) in enumerate(train_dataset):
            batch_loss = train_step(
                encoder, decoder, optimizer,
                enc_inp, dec_inp, dec_tgt,
                teacher_forcing_ratio=tf_ratio,
            )
            total_train_loss += batch_loss.numpy()
            train_batch_count += 1

        # ── Validate ──
        for enc_inp, dec_inp, dec_tgt in val_dataset:
            batch_loss = val_step(encoder, decoder, enc_inp, dec_inp, dec_tgt)
            total_val_loss += batch_loss.numpy()
            val_batch_count += 1

        # ── Epoch statistics ──
        avg_train_loss = total_train_loss / max(train_batch_count, 1)
        avg_val_loss = total_val_loss / max(val_batch_count, 1)
        elapsed = time.time() - epoch_start
        current_lr = float(optimizer.learning_rate)

        tf_str = f" | TF: {tf_ratio:.2f}" if config.USE_SCHEDULED_SAMPLING else ""
        print(
            f"  Epoch {epoch:3d}/{config.EPOCHS} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"LR: {current_lr:.2e}{tf_str} | "
            f"Time: {elapsed:.1f}s"
        )

        # ── Check for improvement ──
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            lr_patience_counter = 0
            # Save the best model
            save_model(encoder, decoder)
        else:
            patience_counter += 1
            lr_patience_counter += 1

            # ── Learning Rate Reduction (only after warmup) ──
            if epoch > config.WARMUP_EPOCHS and lr_patience_counter >= config.LR_PATIENCE:
                old_lr = float(optimizer.learning_rate)
                new_lr = old_lr * config.LR_DECAY_FACTOR

                if new_lr >= config.LR_MIN:
                    optimizer.learning_rate.assign(new_lr)
                    print(f"  ↓ Learning rate reduced: {old_lr:.2e} → {new_lr:.2e}")
                lr_patience_counter = 0

            # ── Early Stopping ──
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print(f"\n  Early stopping at epoch {epoch} (no improvement for {config.EARLY_STOPPING_PATIENCE} epochs)")
                break

        # ── Decay teacher forcing ratio ──
        if config.USE_SCHEDULED_SAMPLING and tf_ratio > 0.5:
            tf_ratio = max(0.5, tf_ratio - config.SCHEDULED_SAMPLING_DECAY)

    print(f"\n  Best validation loss: {best_val_loss:.4f}")

    # IMPORTANT: during training we save the best weights, but without explicitly
    # reloading them here we'd continue using the *last* epoch weights for
    # evaluation/predictions (which can be worse / more overfit).
    try:
        encoder, decoder = load_model_weights(encoder, decoder)
    except Exception as e:
        print(f"  Warning: could not reload best weights ({e}). Using last-epoch weights.")

    print()
    return encoder, decoder


# ═══════════════════════════════════════════════════
# SAVE / LOAD MODEL
# ═══════════════════════════════════════════════════
def save_model(encoder, decoder):
    """Save encoder and decoder weights to disk."""
    # Keras 3 requires the filename to end with `.weights.h5`.
    # (Older Keras versions allowed a directory / prefix.)
    enc_path = os.path.join(config.SAVED_MODELS_DIR, "encoder.weights.h5")
    dec_path = os.path.join(config.SAVED_MODELS_DIR, "decoder.weights.h5")
    encoder.save_weights(enc_path)
    decoder.save_weights(dec_path)


def load_model_weights(encoder, decoder):
    """Load encoder and decoder weights from disk."""
    enc_path = os.path.join(config.SAVED_MODELS_DIR, "encoder.weights.h5")
    dec_path = os.path.join(config.SAVED_MODELS_DIR, "decoder.weights.h5")
    encoder.load_weights(enc_path)
    decoder.load_weights(dec_path)
    print("  Model weights loaded successfully.")
    return encoder, decoder
