# Seq2Seq Title Generation — Complete Guide

## Table of Contents
1. [How Seq2Seq Works](#1-how-seq2seq-works)
2. [How Attention Improves Performance](#2-how-attention-improves-performance)
3. [Tensor Shapes During Training](#3-tensor-shapes-during-training)
4. [Teacher Forcing](#4-teacher-forcing)
5. [Training vs Inference Phase](#5-training-vs-inference-phase)
6. [Suggested Hyperparameters](#6-suggested-hyperparameters)
7. [Ways to Improve Accuracy](#7-ways-to-improve-accuracy)
8. [Common Problems & Solutions](#8-common-problems--solutions)
9. [Project Structure](#9-project-structure)

---

## 1. How Seq2Seq Works

### Overview
Sequence-to-Sequence (Seq2Seq) is a neural network architecture designed to transform one sequence into another. It was originally proposed for machine translation but is widely used for:
- Text summarization
- Title generation (our task!)
- Chatbots
- Question answering

### Architecture

```
┌─────────────────────────┐     ┌─────────────────────────────────┐
│       ENCODER           │     │          DECODER                │
│                         │     │                                 │
│  Input: "I am looking   │     │  Output: "Finding a Chinese     │
│   for a Chinese place"  │     │   Restaurant in the Centre"     │
│                         │     │                                 │
│  ┌─────┐ ┌─────┐ ┌───┐ │     │  ┌───┐  ┌─────┐  ┌───────┐    │
│  │LSTM │→│LSTM │→│...│──┼──→──┼─→│LSTM│→ │LSTM │→ │ ...   │    │
│  └─────┘ └─────┘ └───┘ │     │  └───┘  └─────┘  └───────┘    │
│   ↑        ↑       ↑   │     │   ↑       ↑         ↑          │
│  "I"     "am"    "place"│     │ <start> "finding"  "a"         │
└─────────────────────────┘     └─────────────────────────────────┘
         reads input                    generates output
```

### Step-by-Step Process

1. **Encoder** reads the entire input conversation word by word
2. At each step, the LSTM updates its hidden state, building a "understanding" of the conversation
3. The **final hidden state** (called the "context vector") captures the meaning of the entire input
4. This context is passed to the **Decoder** as its initial state
5. The **Decoder** generates the title one word at a time, starting with `<start>`
6. At each step, the decoder predicts the next word based on:
   - Its current hidden state
   - The previously generated word
   - The attention context (from encoder outputs)
7. Generation stops when `<end>` is produced or max length is reached

### The Bottleneck Problem
Without attention, the entire input sequence must be cormation gets lost. **Attention solves this.**

---

## 2. How Attention Improves Performance

### The Problem Without Attention
Imagine compressing a 200-word conversation into a single 512-dimensional vector. Critical details (restaurant name, location, price) may be lost. The decoder has to generate a title from this compressed representation.
ompressed into a single fixed-size vector (the final LSTM state). This is problematic for long inputs — inf
### How Attention Works

Instead of relying only on the final encoder state, attention lets the decoder **look back at ALL encoder positions** at every generation step.

```
Decoder generating word "Restaurant":

Encoder outputs:  [I] [am] [looking] [for] [a] [Chinese] [RESTAURANT] [in] [the] [centre]
Attention weights: 0.02 0.01  0.03    0.02 0.01  0.15      0.45        0.05  0.06   0.20
                                                    ↑         ↑                       ↑
                                              high attention on relevant words
```

### Bahdanau (Additive) Attention — Our Implementation

At each decoder timestep `t`:

```
score(s_t, h_i) = V · tanh(W1 · s_t + W2 · h_i)

    s_t  = decoder hidden state at time t       (what we're trying to generate)
    h_i  = encoder output at position i         (what the input contained)
    W1   = learnable weight matrix for decoder state
    W2   = learnable weight matrix for encoder outputs
    V    = learnable weight vector for scoring

attention_weights = softmax(scores)             (normalize to probabilities)
context_vector = Σ(attention_weights * h_i)     (weighted sum of encoder outputs)
```

### Why This Helps
- The decoder can "focus" on relevant parts of the input for each output word
- Long-range dependencies are preserved (no information bottleneck)
- The model learns WHICH input words matter for WHICH output words
- Attention weights are interpretable — you can visualize what the model focuses on

---

## 3. Tensor Shapes During Training

Understanding tensor shapes is crucial for debugging. Here are the shapes at each stage for a batch of 64 samples:

### Encoder

| Stage | Tensor | Shape | Description |
|-------|--------|-------|-------------|
| Input | `encoder_input` | `(64, 200)` | 64 chats, each padded to 200 tokens |
| Embedding | `x` | `(64, 200, 256)` | Each token → 256-dim vector |
| LSTM output | `encoder_outputs` | `(64, 200, 512)` | Hidden state at each position |
| Final hidden | `state_h` | `(64, 512)` | Compressed chat representation |
| Final cell | `state_c` | `(64, 512)` | LSTM memory state |

### Attention (at one decoder timestep)

| Stage | Tensor | Shape | Description |
|-------|--------|-------|-------------|
| Decoder state | `s_t` | `(64, 512)` | Current decoder hidden state |
| Expanded state | `s_t_expanded` | `(64, 1, 512)` | For broadcasting |
| Score | `score` | `(64, 200, 1)` | Relevance of each encoder position |
| Weights | `attention_weights` | `(64, 200, 1)` | Softmax probabilities |
| Context | `context_vector` | `(64, 512)` | Weighted encoder information |

### Decoder (at one timestep)

| Stage | Tensor | Shape | Description |
|-------|--------|-------|-------------|
| Input | `decoder_input_t` | `(64, 1)` | One token per sample |
| Embedding | `x` | `(64, 1, 256)` | Token embedding |
| Concat | `x + context` | `(64, 1, 768)` | Embedding + attention context |
| LSTM output | `lstm_out` | `(64, 1, 512)` | Decoder representation |
| Logits | `logits` | `(64, vocab_size)` | Score for each vocabulary word |

### Full Decoder Sequence

The decoder runs for `T` timesteps (max_decoder_len - 1), producing `T` sets of logits. The target for each timestep is the next word in the ground truth title.

---

## 4. Teacher Forcing

### What Is Teacher Forcing?
During training, the decoder receives the **ground truth previous token** as input at each timestep, instead of its own prediction.

### Without Teacher Forcing (Autoregressive)
```
Step 1: Input = <start>           → Predicts "Finding"  ✓
Step 2: Input = "Finding" (pred)  → Predicts "the"      ✗ (should be "a")
Step 3: Input = "the" (wrong!)    → Predicts "Hotel"    ✗ (error cascades!)
Step 4: Input = "Hotel" (wrong!)  → Predicts "in"       ✗
```
One wrong prediction cascades and corrupts the entire output.

### With Teacher Forcing
```
Step 1: Input = <start>           → Predicts "Finding"  ✓
Step 2: Input = "a" (ground truth)→ Predicts "Chinese"  ✓ (correct input!)
Step 3: Input = "Chinese" (GT)    → Predicts "Restaurant" ✓
Step 4: Input = "Restaurant" (GT) → Predicts "in"       ✓
```
Even if the model makes a mistake, it gets the correct token at the next step.

### Trade-offs

| Aspect | With Teacher Forcing | Without |
|--------|---------------------|---------|
| Training speed | Fast convergence | Slow convergence |
| Stability | Very stable | Can diverge |
| Exposure bias | Yes (train ≠ inference) | No |
| Error recovery | Doesn't learn to recover | Learns to recover |

### Our Approach
We use **full teacher forcing** during training. At inference time, we switch to autoregressive decoding (feeding predictions back as input).

---

## 5. Training vs Inference Phase

### Training Phase
```python
# Teacher forcing: use ground truth tokens
for t in range(decoder_seq_len):
    input_token = ground_truth[t]          # ← KNOWN correct token
    logits = decoder(input_token, ...)
    loss += crossentropy(ground_truth[t+1], logits)

# Backpropagate loss through the entire sequence
```

### Inference Phase
```python
# Autoregressive: use own predictions
input_token = <start>
while not done:
    logits = decoder(input_token, ...)
    predicted_token = argmax(logits)        # ← PREDICTED token
    if predicted_token == <end>:
        break
    input_token = predicted_token           # ← Feed prediction back
```

### Key Differences

| Aspect | Training | Inference |
|--------|----------|-----------|
| Decoder input | Ground truth (teacher forcing) | Own predictions |
| Dropout | Enabled | Disabled |
| Gradient computation | Yes | No |
| Batch processing | Batches of 64 | Usually single sample |
| Known sequence length | Yes (target length) | No (stop at `<end>`) |

---

## 6. Suggested Hyperparameters

### Recommended Starting Values

| Parameter | Value | Why |
|-----------|-------|-----|
| Embedding dim | 256 | Good balance for ~6K samples. Larger (512) may overfit. |
| LSTM units | 512 | Sufficient capacity for this task. |
| Batch size | 64 | Good GPU utilization. Use 32 if memory-limited. |
| Learning rate | 0.001 | Adam default. Reduce to 0.0005 if unstable. |
| Dropout | 0.3 | Prevents overfitting on small dataset. |
| Epochs | 50 | With early stopping patience of 5. |
| Encoder vocab | 15,000 | Covers most conversation vocabulary. |
| Decoder vocab | 10,000 | Titles use simpler vocabulary. |
| Gradient clip | 5.0 | Prevents exploding gradients in LSTMs. |

### Tuning Guidelines
- **If training loss is high**: Increase LSTM units, reduce dropout, increase epochs
- **If val loss >> train loss** (overfitting): Increase dropout, reduce LSTM units, add more data
- **If training is unstable**: Reduce learning rate, increase gradient clip threshold
- **If titles are too short**: Increase max_decoder_len, check for early `<end>` prediction

---

## 7. Ways to Improve Accuracy

### Architecture Improvements
1. **Bidirectional LSTM Encoder**: Process input in both directions for richer representations
2. **Multi-layer LSTMs**: Stack 2-3 LSTM layers for deeper feature extraction
3. **GRU instead of LSTM**: Simpler, sometimes performs equally well with fewer parameters
4. **Pre-trained embeddings**: Use GloVe or Word2Vec instead of learning from scratch
5. **Transformer architecture**: Replace LSTM with self-attention (state-of-the-art)

### Training Improvements
1. **Beam Search decoding**: Consider top-k candidates instead of just the best (greedy)
2. **Scheduled Sampling**: Gradually transition from teacher forcing to autoregressive during training
3. **Learning rate scheduling**: Reduce LR when val loss plateaus
4. **Label smoothing**: Prevents overconfident predictions
5. **Data augmentation**: Synonym replacement, back-translation

### Data Improvements
1. **More data**: The single most impactful improvement
2. **Subword tokenization (BPE)**: Handles rare words better than word-level tokenization
3. **Better text cleaning**: Domain-specific preprocessing (e.g., handle reference numbers)
4. **Copy mechanism**: Allow the model to copy words directly from the input

### Post-processing
1. **Length penalty**: Penalize very short titles during decoding
2. **Repetition penalty**: Reduce probability of already-generated tokens
3. **Minimum length**: Force at least N tokens before allowing `<end>`

---

## 8. Common Problems & Solutions

### Problem 1: Repetitive Outputs
**Symptom**: "booking booking booking booking..."

**Causes**:
- Model gets stuck in a loop during autoregressive generation
- Attention focuses on the same encoder position repeatedly

**Solutions**:
- Add a **repetition penalty**: reduce logits for already-predicted tokens
- Use **beam search** instead of greedy decoding
- Add **coverage mechanism**: track which encoder positions have been attended to
- Increase training data / model capacity

### Problem 2: Very Short Titles
**Symptom**: Model generates "booking" then immediately produces `<end>`

**Causes**:
- The model learns that shorter = lower loss (fewer chances to be wrong)
- Padding dominates the target sequences

**Solutions**:
- Add **length penalty** during decoding (penalize `<end>` if too few words generated)
- Set a **minimum output length** before allowing `<end>` token
- Use **length-normalized** beam search scoring

### Problem 3: Generic/Bland Titles
**Symptom**: "Booking a Restaurant" for every restaurant conversation

**Causes**:
- Model learns the most common patterns and ignores specifics
- Not enough model capacity to capture fine details

**Solutions**:
- Use a **copy mechanism** (Pointer-Generator Network) to copy specific names/places from input
- Increase embedding dimension and LSTM units
- Use **pre-trained embeddings** that already know word semantics

### Problem 4: Exposure Bias
**Symptom**: Good training loss but poor actual generation quality

**Causes**:
- During training, the model always sees correct previous tokens (teacher forcing)
- At inference, it sees its own (potentially wrong) predictions — a distribution shift

**Solutions**:
- **Scheduled Sampling**: With probability p, use the model's own prediction instead of ground truth during training. Gradually increase p over epochs.
- **Reinforcement Learning**: Fine-tune with ROUGE/BLEU as reward (SCST - Self-Critical Sequence Training)

### Problem 5: Out-of-Vocabulary (OOV) Words
**Symptom**: Important words (restaurant names, places) appear as `<oov>`

**Causes**:
- Word-level tokenization has a fixed vocabulary
- Rare words (proper nouns) are mapped to `<oov>`

**Solutions**:
- **Increase vocabulary size** (but increases model size)
- Use **subword tokenization** (BPE/SentencePiece) — splits rare words into known sub-parts
- **Copy mechanism**: allow the model to copy rare words directly from the input

---

## 9. Project Structure

```
d:\NLP\claude project\
│
├── config.py              # All hyperparameters and paths (single source of truth)
│
├── data_loader.py          # Load HuggingFace dataset, train/val split
│
├── preprocessing.py        # Text cleaning, tokenization, padding, sequence building
│                           # - clean_text(): lowercase, remove symbols
│                           # - add_decoder_tokens(): wrap with <start>/<end>
│                           # - build_tokenizer(): fit Keras Tokenizer
│                           # - preprocess_data(): full pipeline
│                           # - save/load_tokenizers(): persistence
│
├── model.py                # Neural network architecture
│                           # - Encoder: Embedding → LSTM
│                           # - BahdanauAttention: additive attention
│                           # - Decoder: Embedding → LSTM → Attention → Dense
│
├── train.py                # Training loop
│                           # - masked_loss(): ignore padding in loss
│                           # - train_step(): single batch with teacher forcing
│                           # - val_step(): validation (no gradients)
│                           # - train_model(): full epoch loop with early stopping
│
├── inference.py            # Title generation
│                           # - greedy_decode(): generate one title
│                           # - generate_titles(): batch generation with display
│
├── evaluate.py             # Metrics
│                           # - sentence_bleu(): BLEU-1 through BLEU-4
│                           # - rouge_n(): ROUGE-1, ROUGE-2
│                           # - rouge_l(): ROUGE-L (LCS-based)
│                           # - evaluate_model(): full evaluation pipeline
│
├── main.py                 # Run everything: load → preprocess → build → train → eval
│
├── explanations.md         # This file — theory and best practices
│
└── saved_models/           # Created at runtime
    ├── encoder_weights.*   # Trained encoder parameters
    ├── decoder_weights.*   # Trained decoder parameters
    ├── encoder_tokenizer.pkl  # Fitted encoder tokenizer
    └── decoder_tokenizer.pkl  # Fitted decoder tokenizer
```

### Module Dependency Graph

```
main.py
  ├── config.py          (imported by all modules)
  ├── data_loader.py     (uses: datasets, sklearn)
  ├── preprocessing.py   (uses: tensorflow, numpy)
  ├── model.py           (uses: tensorflow)
  ├── train.py           (uses: tensorflow)
  ├── inference.py       (uses: preprocessing, tensorflow)
  └── evaluate.py        (uses: inference, numpy)
```

---

## Required Dependencies

```bash
pip install tensorflow datasets scikit-learn numpy
```

## Running the Project

```bash
cd "d:\NLP\claude project"
python main.py
```

This will run the complete pipeline and produce:
1. Trained model weights in `saved_models/`
2. Console output with training progress, evaluation scores, and example predictions
