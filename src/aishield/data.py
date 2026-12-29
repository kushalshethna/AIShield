import pandas as pd
from sklearn.model_selection import train_test_split
from .preprocessing import preprocess

def clean(df):
    df = df.dropna(subset=["text", "label"]).copy()
    df = df[df.text.str.strip().astype(bool)]
    df["key"] = df.text.map(lambda t: preprocess(t[:20000]).normalized.lower())
    df = df[df.groupby("key").label.transform("nunique") == 1]  # conflicting labels
    return df.drop_duplicates("key")

def split(train, test, seed=42):
    """Keep the published test set; remove it from train; carve validation from train."""
    train, test = clean(train), clean(test)
    train = train[~train.key.isin(test.key)]
    train, val = train_test_split(train, test_size=0.2, stratify=train.label, random_state=seed)
    return train, val, test

def load_splits(seed=42):
    from datasets import load_dataset
    ds = load_dataset("deepset/prompt-injections")
    return split(ds["train"].to_pandas(), ds["test"].to_pandas(), seed)
