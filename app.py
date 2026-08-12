import streamlit as st
import pandas as pd
import ast

st.set_page_config(page_title="Social Media Threat & Sentiment Monitor", layout="wide")

st.title("Social Media Threat & Sentiment Monitor")
st.caption("An NLP pipeline using POS tagging, NER, and Sentiment Analysis")

# Load pre-generated results (not re-running the pipeline live)
df = pd.read_csv("pipeline_output_full.csv")
df["entities"] = df["entities"].apply(ast.literal_eval)

# --- Sentiment overview ---
st.header("Sentiment Distribution")
sentiment_counts = df["sentiment_label"].value_counts()
st.bar_chart(sentiment_counts)

col1, col2 = st.columns(2)
col1.metric("Negative Tweets", int(sentiment_counts.get("NEGATIVE", 0)))
col2.metric("Positive Tweets", int(sentiment_counts.get("POSITIVE", 0)))

# --- Flagged tweets ---
st.header("Flagged High-Risk Tweets")
flagged = pd.read_csv("flagged_high_risk_tweets.csv")
st.write(f"{len(flagged)} out of {len(df)} tweets flagged")
st.dataframe(flagged[["text", "sentiment_label", "sentiment_score"]])

# --- Explore individual tweets ---
idx = st.slider("Pick a tweet index", 0, len(df) - 1, 0)
idx = st.slider("Pick a tweet index", 0, len(df) - 1, 0)
row = df.iloc[idx]
st.write("**Text:**", row["text"])
st.write("**Sentiment:**", row["sentiment_label"], f"({row['sentiment_score']})")
st.write("**Entities:**", row["entities"])