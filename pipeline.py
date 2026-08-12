import pandas as pd
import spacy
import nltk
from nltk import pos_tag, word_tokenize
from transformers import pipeline
from tqdm import tqdm

tqdm.pandas()

# Load data
df = pd.read_csv("tweets_sample.csv")
df["text"] = df["text"].astype(str)

# --- Load models ---
nlp = spacy.load("en_core_web_sm")
sentiment_pipeline = pipeline("sentiment-analysis")

# --- Sentiment: run in batches for speed ---
texts = df["text"].str.slice(0, 512).tolist()  # Prepares the text for sentiment analysis
print("Running sentiment analysis on", len(texts), "tweets...")
sentiments = sentiment_pipeline(texts, batch_size=32, truncation=True) # Runs sentiment analysis on all 5,000 tweets at once runs in 32 batches
df["sentiment_label"] = [s["label"] for s in sentiments]
df["sentiment_score"] = [round(s["score"], 3) for s in sentiments]

# --- POS tagging + NER: per tweet ---
def get_pos_and_entities(text):
    tokens = word_tokenize(text)
    pos_tags = pos_tag(tokens)
    doc = nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    return pd.Series([pos_tags, entities])

print("Running POS tagging and NER...")
df[["pos_tags", "entities"]] = df["text"].progress_apply(get_pos_and_entities)

df.to_csv("pipeline_output_full.csv", index=False)
print("Done! Processed", len(df), "tweets.")
print(df["sentiment_label"].value_counts())

# Tokenization process of breaking a piece of text into smaller pieces called tokens. most works with words but also punctuation.