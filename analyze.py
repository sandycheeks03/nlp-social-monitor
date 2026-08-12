import pandas as pd
import ast
from collections import Counter
import matplotlib.pyplot as plt

df = pd.read_csv("pipeline_output_full.csv")

# Convert string representations back into Python lists
df["entities"] = df["entities"].apply(ast.literal_eval)

# --- 1. Sentiment distribution chart ---
sentiment_counts = df["sentiment_label"].value_counts()
plt.figure(figsize=(6, 4))
sentiment_counts.plot(kind="bar", color=["red", "green"])
plt.title("Sentiment Distribution Across Tweets")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("sentiment_distribution.png")
print("Saved sentiment_distribution.png")

# --- 2. Most common entity types ---
all_entity_types = [ent_type for ents in df["entities"] for (_, ent_type) in ents]
type_counts = Counter(all_entity_types)
print("\nMost common entity types:")
for ent_type, count in type_counts.most_common(10):
    print(f"  {ent_type}: {count}")

# --- 3. Most common specific entities ---
all_entities = [ent_text for ents in df["entities"] for (ent_text, _) in ents]
entity_counts = Counter(all_entities)
print("\nMost frequently mentioned entities:")
for ent_text, count in entity_counts.most_common(15):
    print(f"  {ent_text}: {count}")