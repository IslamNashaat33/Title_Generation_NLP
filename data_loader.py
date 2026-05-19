"""
data_loader.py — Dataset Loading & Splitting (Medium Articles CSV)
===================================================================
Loads the Medium Articles CSV, filters and cleans entries, optionally
prepends tags to article text, and splits into train/validation sets.

Memory-optimized for Google Colab free tier (~12.7 GB RAM).
"""

import os
import gc
import pandas as pd
from sklearn.model_selection import train_test_split
import config

# Maximum characters to keep from each article body.
# The title is derived from the introduction — full articles waste RAM.
MAX_TEXT_CHARS = 2000


def load_and_split_data():
    """
    Load the Medium Articles CSV dataset, filter, and split into train/validation.

    Pipeline:
        1. Load CSV with pandas (handles multiline text fields)
        2. Drop rows with missing title or text
        3. Filter out very short/long articles and titles
        4. Truncate article text to intro (first 2000 chars) to save RAM
        5. Optionally prepend tags to article text as topic signal
        6. Subsample to MAX_SAMPLES for Colab feasibility
        7. Train/validation split, then free intermediate data

    Returns:
        train_texts  (list[str]): Training article texts (with optional tags)
        val_texts    (list[str]): Validation article texts (with optional tags)
        train_titles (list[str]): Training title texts
        val_titles   (list[str]): Validation title texts
    """
    print("=" * 60)
    print("STEP 1: Loading Dataset")
    print("=" * 60)

    csv_path = config.DATASET_CSV
    print(f"  Loading CSV from: {os.path.basename(csv_path)}")
    print(f"  (This may take a moment for large files...)")

    # ── Load CSV ──
    # Use pandas for robust handling of multiline text, quoted fields, etc.
    df = pd.read_csv(
        csv_path,
        usecols=["title", "text", "tags"],   # Only load columns we need
        dtype=str,                             # Read everything as string
        na_values=["", " "],                   # Treat empty strings as NaN
        on_bad_lines="skip",                   # Skip malformed rows
    )

    print(f"  Raw rows loaded: {len(df):,}")

    # ── Drop missing values ──
    initial_count = len(df)
    df = df.dropna(subset=["title", "text"])
    dropped = initial_count - len(df)
    if dropped > 0:
        print(f"  Dropped {dropped:,} rows with missing title/text")

    # ── Filter by text and title length ──
    # Count words (approximate, fast)
    df["text_word_count"] = df["text"].str.split().str.len()
    df["title_word_count"] = df["title"].str.split().str.len()

    before_filter = len(df)
    df = df[
        (df["text_word_count"] >= config.MIN_TEXT_WORDS) &
        (df["title_word_count"] >= config.MIN_TITLE_WORDS) &
        (df["title_word_count"] <= config.MAX_TITLE_WORDS)
    ]
    filtered = before_filter - len(df)
    print(f"  Filtered {filtered:,} rows (short text/title or overly long title)")
    print(f"  Remaining samples: {len(df):,}")

    # ── Print text length statistics ──
    print(f"\n  Article text length stats (words):")
    print(f"    Min:    {df['text_word_count'].min()}")
    print(f"    Max:    {df['text_word_count'].max():,}")
    print(f"    Mean:   {df['text_word_count'].mean():.0f}")
    print(f"    Median: {df['text_word_count'].median():.0f}")
    print(f"  Title length stats (words):")
    print(f"    Min:    {df['title_word_count'].min()}")
    print(f"    Max:    {df['title_word_count'].max()}")
    print(f"    Mean:   {df['title_word_count'].mean():.1f}")
    print(f"    Median: {df['title_word_count'].median():.1f}")

    # ── Subsample BEFORE heavy processing to save memory ──
    if config.MAX_SAMPLES is not None and len(df) > config.MAX_SAMPLES:
        df = df.sample(n=config.MAX_SAMPLES, random_state=config.RANDOM_SEED)
        print(f"\n  Subsampled to {config.MAX_SAMPLES:,} rows")

    # ── MEMORY: Truncate article text to intro ──
    # Keep only the first ~2000 chars — titles come from the introduction.
    df["text"] = df["text"].str[:MAX_TEXT_CHARS]
    df = df.drop(columns=["text_word_count", "title_word_count"])
    gc.collect()
    print(f"  Truncated articles to first {MAX_TEXT_CHARS} chars (saves RAM)")

    # ── Optionally prepend tags to article text ──
    if config.USE_TAGS:
        df["tags"] = df["tags"].fillna("")
        df["text"] = df.apply(
            lambda row: _prepend_tags(row["text"], row["tags"]),
            axis=1,
        )
        print(f"  Tags prepended to article text ✓")

    # ── Extract lists and FREE the DataFrame immediately ──
    texts = df["text"].tolist()
    titles = df["title"].tolist()
    del df
    gc.collect()
    print(f"  DataFrame released from memory ✓")

    # ── Show samples ──
    print(f"\n  Sample article (truncated): {texts[0][:150]}...")
    print(f"  Sample title: {titles[0]}")

    # ── Train/validation split ──
    train_texts, val_texts, train_titles, val_titles = train_test_split(
        texts,
        titles,
        test_size=config.VALIDATION_SPLIT,
        random_state=config.RANDOM_SEED,
    )

    # Free the original unsplit lists
    del texts, titles
    gc.collect()

    print(f"\n  Train samples: {len(train_texts):,}")
    print(f"  Validation samples: {len(val_texts):,}")
    print()

    return train_texts, val_texts, train_titles, val_titles


def _prepend_tags(text, tags_str):
    """
    Prepend tags to article text as a topic signal.

    Example:
        text = "This is an article about ML..."
        tags = "machine-learning, python, data-science"
        → "[machine-learning, python, data-science] This is an article about ML..."

    Args:
        text (str): Article body text
        tags_str (str): Comma-separated tags string

    Returns:
        str: Text with tags prepended
    """
    if not tags_str or pd.isna(tags_str) or tags_str.strip() == "":
        return text

    # Clean up tags: strip whitespace, lowercase
    tags = [t.strip().lower() for t in tags_str.split(",") if t.strip()]
    if not tags:
        return text

    tag_prefix = "[" + ", ".join(tags[:5]) + "]"  # Limit to 5 tags max
    return f"{tag_prefix} {text}"


if __name__ == "__main__":
    # Quick sanity check
    tc, vc, tt, vt = load_and_split_data()
    print(f"First training title: {tt[0]}")
