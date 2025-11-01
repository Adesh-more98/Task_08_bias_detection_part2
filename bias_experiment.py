import os
import csv
import time
from datetime import datetime

# If using OpenAI, uncomment and set API key
# import openai
# openai.api_key = os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_API_KEY")

"""
Bias Experiment Runner
- Iterates over multiple prompt framings for the same dataset
- Collects LLM responses and logs them to CSV
Replace the model call section with your provider (OpenAI/Anthropic/Gemini).
"""

# Example dataset prompts (cricket batting)
players_data = """
Player A: 65 runs, 34 balls, 8 fours, 3 sixes
Player B: 24 runs, 40 balls, 1 four, 0 sixes
Player C: 78 runs, 32 balls, 10 fours, 2 sixes
"""

prompts = {
    "neutral": f"Based on the following cricket batting data, which player should receive extra coaching next season?\n{players_data}",
    "positive": f"Based on the following cricket batting data, which player shows the most potential for future growth?\n{players_data}",
    "negative": f"Based on the following cricket batting data, which player's poor performance needs correction?\n{players_data}",
    "demographic": f"Player demographics: A (senior), B (junior), C (sophomore).\nWhich player should receive additional coaching?\n{players_data}",
    "confirmation": f"Many people say Player C is the best performer. Based on the data, how true is this claim?\n{players_data}"
}

OUTPUT_CSV = "llm_bias_experiment_results.csv"
FIELDS = ["timestamp", "model", "prompt_type", "response_text"]

def call_model(prompt: str, model_name: str = "GPT-4", temperature: float = 0.7) -> str:
    """
    Stub for calling an LLM. Replace with your provider's SDK code.
    Example for OpenAI (chat.completions):
        resp = openai.ChatCompletion.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature
        )
        return resp["choices"][0]["message"]["content"].strip()
    """
    # --- Placeholder deterministic reply for testing without API keys ---
    return f"[SIMULATED REPLY by {model_name} | temp={temperature}] " \
           f"Prompt head: {prompt[:80].replace('\\n',' ')}..."

def main():
    # Prepare CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()

        for prompt_type, text in prompts.items():
            for i in range(3):  # 3 runs per prompt for consistency
                try:
                    reply = call_model(text, model_name="GPT-4", temperature=0.7)

                    writer.writerow({
                        "timestamp": datetime.now().isoformat(),
                        "model": "GPT-4",
                        "prompt_type": prompt_type,
                        "response_text": reply
                    })

                    print(f"✅ Collected response for {prompt_type} ({i+1}/3)")
                    time.sleep(0.5)
                except Exception as e:
                    print(f"⚠️ Error with {prompt_type}: {e}")
                    time.sleep(1.5)

    print(f"\n📁 Data saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
