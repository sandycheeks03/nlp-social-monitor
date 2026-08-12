import pandas as pd
import ast

df = pd.read_csv("pipeline_output_full.csv")
df["entities"] = df["entities"].apply(ast.literal_eval)

# Keywords commonly associated with scams, threats, or urgent harmful content
risk_keywords = [
    "hack", "hacked", "scam", "phishing", "virus", "malware",
    "threat", "attack", "urgent", "warning", "danger", "stolen",
    "leak", "breach", "fraud", "suspicious", "click here", "password"
]

def contains_risk_keyword(text):
    text_lower = str(text).lower()
    return any(keyword in text_lower for keyword in risk_keywords)

# Flag: negative sentiment (high confidence) + risk keyword present
df["has_risk_keyword"] = df["text"].apply(contains_risk_keyword)
df["is_flagged"] = (
    (df["sentiment_label"] == "NEGATIVE")
    & (df["sentiment_score"] > 0.90)
    & (df["has_risk_keyword"])
)

flagged = df[df["is_flagged"]]

print(f"Flagged {len(flagged)} out of {len(df)} tweets as high-risk\n")
print(flagged[["text", "sentiment_label", "sentiment_score"]].to_string())

flagged.to_csv("flagged_high_risk_tweets.csv", index=False)
print("\nSaved flagged_high_risk_tweets.csv")