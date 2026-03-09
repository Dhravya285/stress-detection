import re
import pandas as pd

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)   # remove URLs
    text = re.sub(r"@\w+", "", text)              # remove mentions
    text = re.sub(r"#\w+", "", text)              # remove hashtags
    text = re.sub(r"[^a-zA-Z\s]", "", text)       # remove special chars
    text = re.sub(r"\s+", " ", text)              # remove extra spaces
    return text.strip()

def map_stress_label(label):
    """Convert label to binary: 1 = stress, 0 = no stress"""
    if isinstance(label, int):
        return label  # already 0/1
    return 1 if str(label).lower() in ["1", "stress", "yes"] else 0

def preprocess_dataframe(df, text_col="text", label_col="label"):
    df = df.copy()
    df[text_col] = df[text_col].apply(clean_text)
    df = df.dropna(subset=[text_col])
    df = df[df[text_col].str.len() > 5]    # remove very short texts
    df = df.drop_duplicates(subset=[text_col])
    df[label_col] = df[label_col].apply(map_stress_label)
    return df

if __name__ == "__main__":
    df = pd.read_csv("data/raw/dreaddit_train.csv")
    print("Columns:", df.columns.tolist())
    print(df.head(3))