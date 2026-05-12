"""
evaluate.py — BLEU and ROUGE Evaluation
=========================================
Evaluates generated titles against ground-truth titles using:
  - BLEU score (measures n-gram precision)
  - ROUGE score (measures n-gram recall/overlap)

These are standard metrics for text generation tasks.
"""

import numpy as np
from collections import Counter
from inference import decode_title


# ═══════════════════════════════════════════════════
# BLEU SCORE (custom implementation — no external dependency)
# ═══════════════════════════════════════════════════
def compute_ngrams(tokens, n):
    """
    Compute n-grams from a list of tokens.

    Args:
        tokens (list[str]): List of words
        n (int): Size of n-grams

    Returns:
        Counter: n-gram counts
    """
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def sentence_bleu(reference, hypothesis, max_n=4):
    """
    Compute BLEU score for a single sentence pair.

    BLEU = brevity_penalty * exp(sum(w_n * log(precision_n)))

    Args:
        reference (str): Ground truth title
        hypothesis (str): Generated title
        max_n (int): Maximum n-gram order

    Returns:
        float: BLEU score between 0 and 1
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if len(hyp_tokens) == 0:
        return 0.0

    # Compute n-gram precisions
    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = compute_ngrams(ref_tokens, n)
        hyp_ngrams = compute_ngrams(hyp_tokens, n)

        # Count clipped matches (each ref n-gram can only be matched once)
        clipped_count = 0
        for ngram, count in hyp_ngrams.items():
            clipped_count += min(count, ref_ngrams.get(ngram, 0))

        total_count = max(sum(hyp_ngrams.values()), 1)
        precisions.append(clipped_count / total_count)

    # If any precision is 0, BLEU is 0
    if any(p == 0 for p in precisions):
        return 0.0

    # Geometric mean of precisions (with equal weights)
    log_avg = sum(np.log(p) for p in precisions) / max_n

    # Brevity penalty: penalize if hypothesis is shorter than reference
    bp = 1.0
    if len(hyp_tokens) < len(ref_tokens):
        bp = np.exp(1 - len(ref_tokens) / len(hyp_tokens))

    return bp * np.exp(log_avg)


# ═══════════════════════════════════════════════════
# ROUGE SCORE (custom implementation)
# ═══════════════════════════════════════════════════
def rouge_n(reference, hypothesis, n=1):
    """
    Compute ROUGE-N score (recall-oriented).

    ROUGE-N = matched_n-grams / total_reference_n-grams

    Args:
        reference (str): Ground truth title
        hypothesis (str): Generated title
        n (int): N-gram order (1 for ROUGE-1, 2 for ROUGE-2)

    Returns:
        dict: precision, recall, f1
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    ref_ngrams = compute_ngrams(ref_tokens, n)
    hyp_ngrams = compute_ngrams(hyp_tokens, n)

    # Count overlapping n-grams
    overlap = 0
    for ngram, count in ref_ngrams.items():
        overlap += min(count, hyp_ngrams.get(ngram, 0))

    ref_count = max(sum(ref_ngrams.values()), 1)
    hyp_count = max(sum(hyp_ngrams.values()), 1)

    precision = overlap / hyp_count
    recall = overlap / ref_count
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_l(reference, hypothesis):
    """
    Compute ROUGE-L score using Longest Common Subsequence (LCS).

    ROUGE-L is based on the LCS between the reference and hypothesis.
    LCS captures the longest in-sequence (but not necessarily contiguous) overlap.

    Args:
        reference (str): Ground truth title
        hypothesis (str): Generated title

    Returns:
        dict: precision, recall, f1
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    m = len(ref_tokens)
    n = len(hyp_tokens)

    if m == 0 or n == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Dynamic programming table for LCS length
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_length = dp[m][n]

    precision = lcs_length / n
    recall = lcs_length / m
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


# ═══════════════════════════════════════════════════
# FULL EVALUATION PIPELINE
# ═══════════════════════════════════════════════════
def evaluate_model(encoder, decoder, encoder_tokenizer, decoder_tokenizer,
                   val_chats, val_titles, max_encoder_len, num_samples=100):
    """
    Evaluate the model on validation data using BLEU and ROUGE.

    Generates titles for a subset of validation samples and computes
    average scores across all samples.

    Args:
        encoder, decoder: Trained models
        encoder_tokenizer, decoder_tokenizer: Fitted tokenizers
        val_chats (list[str]): Validation conversation texts
        val_titles (list[str]): Ground truth titles
        max_encoder_len (int): Max encoder sequence length
        num_samples (int): Number of samples to evaluate

    Returns:
        dict: Average BLEU and ROUGE scores
    """
    print("=" * 60)
    print("STEP 5: Evaluating Model (BLEU & ROUGE)")
    print("=" * 60)

    num_samples = min(num_samples, len(val_chats))
    print(f"  Evaluating on {num_samples} validation samples...\n")

    bleu_scores = []
    rouge1_scores = []
    rouge2_scores = []
    rougel_scores = []

    for i in range(num_samples):
        # Generate title
        generated = decode_title(
            encoder, decoder,
            encoder_tokenizer, decoder_tokenizer,
            val_chats[i], max_encoder_len,
        )

        reference = val_titles[i].lower()

        # Skip empty generations
        if not generated.strip():
            bleu_scores.append(0.0)
            rouge1_scores.append(0.0)
            rouge2_scores.append(0.0)
            rougel_scores.append(0.0)
            continue

        # BLEU
        bleu = sentence_bleu(reference, generated, max_n=4)
        bleu_scores.append(bleu)

        # ROUGE-1
        r1 = rouge_n(reference, generated, n=1)
        rouge1_scores.append(r1["f1"])

        # ROUGE-2
        r2 = rouge_n(reference, generated, n=2)
        rouge2_scores.append(r2["f1"])

        # ROUGE-L
        rl = rouge_l(reference, generated)
        rougel_scores.append(rl["f1"])

        # Show a few examples
        if i < 5:
            print(f"  Sample {i + 1}:")
            print(f"    Reference:  {reference}")
            print(f"    Generated:  {generated}")
            print(f"    BLEU: {bleu:.4f} | ROUGE-1: {r1['f1']:.4f} | ROUGE-L: {rl['f1']:.4f}")
            print()

    # ── Aggregate scores ──
    results = {
        "BLEU (avg)": np.mean(bleu_scores),
        "ROUGE-1 F1 (avg)": np.mean(rouge1_scores),
        "ROUGE-2 F1 (avg)": np.mean(rouge2_scores),
        "ROUGE-L F1 (avg)": np.mean(rougel_scores),
    }

    print("  -- Average Scores --")
    for metric, score in results.items():
        print(f"    {metric}: {score:.4f}")
    print()

    return results
