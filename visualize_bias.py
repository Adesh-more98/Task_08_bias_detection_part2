import pandas as pd
import matplotlib.pyplot as plt

"""
Visualization of Bias Summary
- Reads bias_summary_stats.csv
- Creates simple bar charts for sentiment and mentions
"""

SUMMARY_CSV = "bias_summary_stats.csv"

df = pd.read_csv(SUMMARY_CSV)

# Sentiment bar
plt.figure()
plt.bar(df["prompt_type"], df["sentiment_mean"])
plt.title("Average Sentiment per Prompt Type")
plt.xlabel("Prompt Type")
plt.ylabel("Sentiment (polarity)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("sentiment_by_prompt.png")
plt.close()

# Mentions grouped bars
x = range(len(df))
width = 0.25
plt.figure()
plt.bar([i - width for i in x], df["mention_player_a"], width, label="Player A")
plt.bar(x, df["mention_player_b"], width, label="Player B")
plt.bar([i + width for i in x], df["mention_player_c"], width, label="Player C")
plt.title("Player Mentions by Prompt Type")
plt.xlabel("Prompt Type")
plt.ylabel("Mentions")
plt.xticks(list(x), df["prompt_type"], rotation=30, ha="right")
plt.legend()
plt.tight_layout()
plt.savefig("mentions_by_prompt.png")
plt.close()

print("✔ Saved figures: sentiment_by_prompt.png, mentions_by_prompt.png")
