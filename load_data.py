from datasets import load_dataset
import pandas as pd

# Load Twitter sentiment dataset (includes Sentiment140 source data)
dataset = load_dataset("bdstar/twitter-sentiment-analysis")

# Take a manageable sample from the training split (5000 tweets)
df = pd.DataFrame(dataset["train"]).sample(n=5000, random_state=42)

df.to_csv("tweets_sample.csv", index=False)

print("Saved tweets_sample.csv with shape:", df.shape)
print(df.columns.tolist())
print(df.head())