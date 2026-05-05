import os
import requests
import hashlib
from concurrent.futures import ThreadPoolExecutor

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

URL = "http://localhost:30001/v1/chat/completions"

PROMPT = "Explain quantum entanglement in simple terms."

SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]
NUM_ROUNDS = 3


def call_api(seed):
    payload = {
        "model": "Qwen/Qwen3.5-397B-A17B-FP8",
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 1000,
        "seed": seed,
    }

    r = requests.post(URL, json=payload)
    r.raise_for_status()

    text = r.json()["choices"][0]["message"]["content"]
    h = hashlib.sha256(text.encode()).hexdigest()

    print(f"\n--- SEED {seed} ---")
    print(text[:200], "...")  # tránh spam quá dài

    return seed, h


# ---- Run multiple rounds ----
all_results = []

for round_id in range(NUM_ROUNDS):
    print(f"\n================ ROUND {round_id} ================")

    with ThreadPoolExecutor(max_workers=len(SEEDS)) as ex:
        results = list(ex.map(call_api, SEEDS))

    # convert to dict: seed -> hash
    round_dict = {seed: h for seed, h in results}
    all_results.append(round_dict)


# ---- Analysis ----
print("\n====================")
print("FINAL ANALYSIS (per seed)")
print("====================")

for seed in SEEDS:
    hashes = [round_dict[seed] for round_dict in all_results]

    if len(set(hashes)) == 1:
        print(f"Seed {seed}: ✅ deterministic")
    else:
        print(f"Seed {seed}: ❌ NON-deterministic")