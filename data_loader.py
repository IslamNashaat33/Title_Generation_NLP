"""
data_loader.py — Dataset Loading & Splitting
=============================================
Loads the HuggingFace dataset and splits it into train/validation sets.
"""

from datasets import load_dataset
from sklearn.model_selection import train_test_split
import config


def load_and_split_data():
    """
    Load the chats_with_title dataset and split into train/validation.

    Returns:
        train_chats  (list[str]): Training conversation texts
        val_chats    (list[str]): Validation conversation texts
        train_titles (list[str]): Training title texts
        val_titles   (list[str]): Validation title texts
    """
    print("=" * 60)
    print("STEP 1: Loading Dataset")
    print("=" * 60)

    # Load the dataset from HuggingFace
    ds = load_dataset(config.DATASET_NAME)

    # The dataset has a single 'train' split — we'll create our own val split
    data = ds["train"]

    # Extract the two columns we need
    chats = data["chats"]       # List of conversation strings
    titles = data["title"]      # List of title strings

    print(f"  Total samples loaded: {len(chats)}")
    print(f"  Sample chat (truncated): {chats[0][:120]}...")
    print(f"  Sample title: {titles[0]}")

    # Split into train and validation sets
    train_chats, val_chats, train_titles, val_titles = train_test_split(
        chats,
        titles,
        test_size=config.VALIDATION_SPLIT,
        random_state=config.RANDOM_SEED,
    )

    print(f"\n  Train samples: {len(train_chats)}")
    print(f"  Validation samples: {len(val_chats)}")
    print()

    return train_chats, val_chats, train_titles, val_titles


if __name__ == "__main__":
    # Quick sanity check
    tc, vc, tt, vt = load_and_split_data()
    print(f"First training title: {tt[0]}")
