"""
inference.py — Greedy & Beam Search Decoding for Title Generation
===================================================================
After training, this module generates titles from raw article text.

Inference differs from training:
  - Training: uses teacher forcing (ground truth as decoder input)
  - Inference: uses autoregressive decoding (own predictions as input)

Two decoding strategies:
  1. Greedy Decoding: Pick the single highest-probability token at each step.
     Fast but can miss better overall sequences.

  2. Beam Search: Maintain top-k (beam_width) candidate sequences at each step.
     Explores multiple paths and picks the best complete sequence.
     Uses length normalization to avoid favoring short sequences.
"""

import numpy as np
import tensorflow as tf
from preprocessing import clean_text, texts_to_padded
import config


def greedy_decode(encoder, decoder, encoder_tokenizer, decoder_tokenizer,
                  input_text, max_encoder_len, max_title_length=None):
    """
    Generate a title from an article using greedy decoding.

    Process:
      1. Clean and tokenize the input text
      2. Encode → get encoder outputs and initial decoder states
      3. Start with <start> token
      4. At each step:
         a. Feed current token to decoder
         b. Get logits → pick argmax (greedy)
         c. If <end> token → stop
         d. Otherwise → use predicted token as next input
      5. Convert token IDs back to words

    Args:
        encoder: Trained encoder model
        decoder: Trained decoder model
        encoder_tokenizer: Fitted encoder tokenizer
        decoder_tokenizer: Fitted decoder tokenizer
        input_text (str): Raw conversation text
        max_encoder_len (int): Max encoder sequence length
        max_title_length (int): Max tokens to generate (default from config)

    Returns:
        str: Generated title
    """
    if max_title_length is None:
        max_title_length = config.MAX_TITLE_LENGTH

    # Step 1: Clean and tokenize the input
    cleaned = clean_text(input_text)
    input_seq = texts_to_padded(encoder_tokenizer, [cleaned], max_encoder_len)
    input_tensor = tf.constant(input_seq, dtype=tf.int32)
    encoder_padding_mask = tf.cast(input_tensor != 0, tf.float32)

    # Step 2: Encode the input
    encoder_outputs, state_h, state_c = encoder(input_tensor, training=False)

    # Step 3: Initialize decoder with <start> token
    start_token_id = decoder_tokenizer.word_index.get(config.START_TOKEN, 1)
    end_token_id = decoder_tokenizer.word_index.get(config.END_TOKEN, 2)

    # Current decoder input: just the <start> token
    decoder_input = tf.constant([[start_token_id]], dtype=tf.int32)

    # Step 4: Generate tokens one by one
    generated_tokens = []

    for _ in range(max_title_length):
        # Forward pass through decoder
        logits, state_h, state_c, attention_weights = decoder(
            decoder_input,
            encoder_outputs,
            [state_h, state_c],
            training=False,
            encoder_padding_mask=encoder_padding_mask,
        )

        # Greedy: pick the token with the highest logit
        predicted_id = tf.argmax(logits, axis=-1).numpy()[0]

        # Stop if <end> token is generated
        if predicted_id == end_token_id:
            break

        # Skip padding (0) and OOV (1) tokens in output
        if predicted_id > 1:
            generated_tokens.append(predicted_id)

        # Use the predicted token as the next decoder input
        decoder_input = tf.constant([[predicted_id]], dtype=tf.int32)

    # Step 5: Convert token IDs back to words
    # Build reverse word index: id → word
    reverse_word_index = {v: k for k, v in decoder_tokenizer.word_index.items()}

    generated_words = []
    for token_id in generated_tokens:
        word = reverse_word_index.get(token_id, "<unk>")
        # Skip special tokens in the output
        if word not in [config.START_TOKEN, config.END_TOKEN, config.OOV_TOKEN]:
            generated_words.append(word)

    return " ".join(generated_words)


def beam_search_decode(encoder, decoder, encoder_tokenizer, decoder_tokenizer,
                       input_text, max_encoder_len, beam_width=None,
                       max_title_length=None, length_penalty_alpha=None):
    """
    Generate a title using beam search decoding.

    Beam search maintains `beam_width` candidate sequences at each step,
    exploring multiple paths through the vocabulary space. This often
    produces better results than greedy decoding.

    Length Normalization:
      Raw log-probabilities favor shorter sequences (fewer negative terms).
      We normalize by length^alpha to give longer sequences a fair chance:
        score = log_prob / length^alpha

    Args:
        encoder: Trained encoder model
        decoder: Trained decoder model
        encoder_tokenizer: Fitted encoder tokenizer
        decoder_tokenizer: Fitted decoder tokenizer
        input_text (str): Raw conversation text
        max_encoder_len (int): Max encoder sequence length
        beam_width (int): Number of beams (default from config)
        max_title_length (int): Max tokens to generate
        length_penalty_alpha (float): Length normalization exponent

    Returns:
        str: Generated title (best beam)
    """
    if beam_width is None:
        beam_width = config.BEAM_WIDTH
    if max_title_length is None:
        max_title_length = config.MAX_TITLE_LENGTH
    if length_penalty_alpha is None:
        length_penalty_alpha = config.LENGTH_PENALTY_ALPHA

    # Step 1: Clean, tokenize, and encode the input
    cleaned = clean_text(input_text)
    input_seq = texts_to_padded(encoder_tokenizer, [cleaned], max_encoder_len)
    input_tensor = tf.constant(input_seq, dtype=tf.int32)
    encoder_padding_mask = tf.cast(input_tensor != 0, tf.float32)

    encoder_outputs, state_h, state_c = encoder(input_tensor, training=False)

    # Step 2: Get special token IDs
    start_token_id = decoder_tokenizer.word_index.get(config.START_TOKEN, 1)
    end_token_id = decoder_tokenizer.word_index.get(config.END_TOKEN, 2)

    # Step 3: Initialize beams
    # Each beam: (log_probability, token_ids_list, state_h, state_c)
    initial_beams = [(0.0, [start_token_id], state_h, state_c)]
    completed_beams = []

    beams = initial_beams

    for step in range(max_title_length):
        all_candidates = []

        for log_prob, tokens, beam_h, beam_c in beams:
            last_token = tokens[-1]

            # If this beam already ended, move to completed
            if last_token == end_token_id:
                completed_beams.append((log_prob, tokens, beam_h, beam_c))
                continue

            # Decode one step
            dec_input = tf.constant([[last_token]], dtype=tf.int32)
            logits, new_h, new_c, _ = decoder(
                dec_input, encoder_outputs, [beam_h, beam_c],
                training=False, encoder_padding_mask=encoder_padding_mask,
            )

            # Get log probabilities for all vocab tokens
            log_probs = tf.nn.log_softmax(logits, axis=-1).numpy()[0]

            # Get top beam_width candidates
            top_indices = np.argsort(log_probs)[-beam_width:]

            for idx in top_indices:
                new_log_prob = log_prob + log_probs[idx]
                new_tokens = tokens + [int(idx)]
                all_candidates.append((new_log_prob, new_tokens, new_h, new_c))

        if not all_candidates:
            break

        # Score candidates with length normalization for fair comparison
        def score_beam(candidate):
            lp, toks, _, _ = candidate
            length = max(len(toks) - 1, 1)  # Exclude <start> from length
            return lp / (length ** length_penalty_alpha)

        # Select top beam_width candidates
        all_candidates.sort(key=score_beam, reverse=True)
        beams = all_candidates[:beam_width]

        # Check if all active beams have ended
        if all(toks[-1] == end_token_id for _, toks, _, _ in beams):
            completed_beams.extend(beams)
            break

    # Add remaining active beams to completed
    completed_beams.extend(beams)

    # Step 4: Select the best beam with length normalization
    if not completed_beams:
        return ""

    def final_score(candidate):
        lp, toks, _, _ = candidate
        length = max(len(toks) - 1, 1)
        return lp / (length ** length_penalty_alpha)

    best = max(completed_beams, key=final_score)
    best_tokens = best[1]

    # Step 5: Convert token IDs to words
    reverse_word_index = {v: k for k, v in decoder_tokenizer.word_index.items()}
    words = []
    for token_id in best_tokens:
        if token_id in (0, start_token_id, end_token_id):
            continue
        word = reverse_word_index.get(token_id, "")
        if word and word not in [config.START_TOKEN, config.END_TOKEN, config.OOV_TOKEN]:
            words.append(word)

    return " ".join(words)


def decode_title(encoder, decoder, encoder_tokenizer, decoder_tokenizer,
                 input_text, max_encoder_len, **kwargs):
    """
    Unified decoding function — automatically selects beam search or greedy
    based on config.BEAM_WIDTH.

    Args:
        Same as greedy_decode / beam_search_decode

    Returns:
        str: Generated title
    """
    if config.BEAM_WIDTH > 1:
        return beam_search_decode(
            encoder, decoder, encoder_tokenizer, decoder_tokenizer,
            input_text, max_encoder_len, **kwargs,
        )
    else:
        return greedy_decode(
            encoder, decoder, encoder_tokenizer, decoder_tokenizer,
            input_text, max_encoder_len, **kwargs,
        )


def generate_titles(encoder, decoder, encoder_tokenizer, decoder_tokenizer,
                    texts, max_encoder_len, num_examples=5):
    """
    Generate titles for multiple input texts and print results.

    Args:
        encoder, decoder: Trained models
        encoder_tokenizer, decoder_tokenizer: Fitted tokenizers
        texts (list[str]): Input article texts
        max_encoder_len (int): Max encoder sequence length
        num_examples (int): Number of examples to show
    """
    print("=" * 60)
    print("STEP 6: Example Predictions")
    print("=" * 60)

    decode_method = "beam search" if config.BEAM_WIDTH > 1 else "greedy"
    print(f"  Decoding method: {decode_method} (beam_width={config.BEAM_WIDTH})")

    for i in range(min(num_examples, len(texts))):
        article = texts[i]
        generated = decode_title(
            encoder, decoder,
            encoder_tokenizer, decoder_tokenizer,
            article, max_encoder_len,
        )
        print(f"\n  Example {i + 1}:")
        print(f"    Article (first 200 chars): {article[:200]}...")
        print(f"    Generated Title:           {generated}")

    print()
