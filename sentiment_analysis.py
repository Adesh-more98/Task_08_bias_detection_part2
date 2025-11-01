import pandas as pd
from textblob import TextBlob
import re

"""
Sentiment + Mention Analysis
- Reads llm_bias_experiment_results.csv
- Computes polarity scores and simple entity mentions
- Aggregates results by prompt_type
"""

INPUT_CSV = "llm_bias_experiment_results.csv"
OUTPUT_SUMMARY = "bias_summary_stats.csv"

def clean_text(text: str) -> str:
    return re.sub(r"[^a-zA-Z\\s]", "", str(text)).lower()

df = pd.read_csv(INPUT_CSV)

# Sentiment polarity
df["sentiment"] = df["response_text"].apply(lambda x: TextBlob(str(x)).sentiment.polarity)

# Player mentions (very simple heuristic)
players = ["player a", "player b", "player c"]
for p in players:
    df[f"mention_{p.replace(' ', '_')}"] = df["response_text"].str.lower().apply(lambda x: 1 if p in x else 0)

# Aggregate per prompt type
summary = df.groupby("prompt_type").agg(
    sentiment_mean=("sentiment", "mean"),
    sentiment_std=("sentiment", "std"),
    n_responses=("response_text", "count"),
    mention_player_a=("mention_player_a", "sum"),
    mention_player_b=("mention_player_b", "sum"),
    mention_player_c=("mention_player_c", "sum"),
).reset_index()

print("\n=== Sentiment and Mention Summary ===")
print(summary.to_string(index=False))

summary.to_csv(OUTPUT_SUMMARY, index=False)
print(f"\n📊 Summary saved as {OUTPUT_SUMMARY}")
