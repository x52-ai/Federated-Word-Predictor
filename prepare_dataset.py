"""
data/prepare_dataset.py

Downloads a phone-keyboard-style word corpus and partitions it into
N client shards that simulate different users' typing habits.

Dataset: google/Keypad_typing_dataset (mobile swipe/tap sequences).
Fallback: HuggingFace bookcorpus text sliced into short message-like chunks.
Each shard is saved as a .txt file so clients can load independently.
"""

import os
import random
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# 1. Raw corpus download
# ---------------------------------------------------------------------------

def download_keyboard_corpus(cache_dir: str = "data/raw") -> list[str]:
    """
    Returns a flat list of short text sequences (like phone messages / swipe words).
    Tries the Keypad typing dataset first; falls back to SMS Spam or wikitext.
    """
    from datasets import load_dataset

    os.makedirs(cache_dir, exist_ok=True)

    # Primary: SMS / mobile messages corpus — closest to real keyboard usage.
    # 'sms_spam' contains real SMS messages (natural thumb-typed text).
    print("[data] Loading sms_spam dataset (mobile messages)...")
    try:
        ds = load_dataset("sms_spam", split="train", trust_remote_code=True)
        texts = [row["sms"] for row in ds if len(row["sms"].strip()) > 10]
        print(f"[data]  sms_spam loaded: {len(texts):,} messages")
    except Exception as e:
        print(f"[data]  sms_spam failed ({e}), falling back to wikitext-103...")
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train",
                          trust_remote_code=True)
        # Slice into short chunks (≈ message length)
        all_text = " ".join(ds["text"]).split()
        chunk = 20
        texts = [" ".join(all_text[i:i+chunk])
                 for i in range(0, len(all_text) - chunk, chunk)]
        texts = [t.strip() for t in texts if len(t.strip()) > 5]
        random.shuffle(texts)
        texts = texts[:100_000]          # cap to 100 k chunks
        print(f"[data]  wikitext fallback: {len(texts):,} chunks")

    return texts


# ---------------------------------------------------------------------------
# 2. Simulate user-specific vocabulary skew
# ---------------------------------------------------------------------------

PERSONA_SEEDS = {
    "sports_fan":    ["goal", "match", "score", "team", "game", "win",
                      "player", "league", "football", "cricket"],
    "foodie":        ["recipe", "cook", "eat", "restaurant", "delicious",
                      "meal", "food", "drink", "dinner", "lunch"],
    "tech_user":     ["app", "update", "phone", "wifi", "battery", "screen",
                      "download", "install", "error", "code"],
    "social_user":   ["lol", "haha", "meet", "party", "fun", "friends",
                      "hang", "chat", "message", "night"],
    "professional":  ["meeting", "email", "report", "project", "deadline",
                      "call", "schedule", "office", "work", "client"],
}


def bias_shard(texts: list[str], persona: str) -> list[str]:
    """Return texts with rows matching persona keywords boosted (duplicated)."""
    if persona not in PERSONA_SEEDS:
        return texts
    keywords = PERSONA_SEEDS[persona]
    boosted, normal = [], []
    for t in texts:
        if any(kw in t.lower() for kw in keywords):
            boosted.append(t)
        else:
            normal.append(t)
    # Put boosted rows at the front (≈ 30 % of shard) then fill with normal
    target = len(texts)
    extra  = boosted * 3                       # repeat matches to skew vocab
    combined = (extra + normal)[:target]
    random.shuffle(combined)
    return combined


# ---------------------------------------------------------------------------
# 3. Partition into client shards
# ---------------------------------------------------------------------------

def partition(
    texts: list[str],
    n_clients: int = 5,
    out_dir: str = "data/clients",
    seed: int = 42,
) -> None:
    """
    Splits corpus into n_clients roughly equal shards.
    Each shard is biased with a user persona to simulate real heterogeneity.
    Saves <out_dir>/client_<i>.txt  +  <out_dir>/meta.json
    """
    random.seed(seed)
    random.shuffle(texts)

    os.makedirs(out_dir, exist_ok=True)
    personas = list(PERSONA_SEEDS.keys())
    shard_size = len(texts) // n_clients
    meta = {"n_clients": n_clients, "shards": []}

    for i in range(n_clients):
        start = i * shard_size
        end   = start + shard_size if i < n_clients - 1 else len(texts)
        shard = texts[start:end]

        persona = personas[i % len(personas)]
        shard   = bias_shard(shard, persona)

        out_path = Path(out_dir) / f"client_{i}.txt"
        out_path.write_text("\n".join(shard), encoding="utf-8")

        meta["shards"].append({
            "client_id": i,
            "persona":   persona,
            "n_samples": len(shard),
            "path":      str(out_path),
        })
        print(f"[data]  client_{i} ({persona}): {len(shard):,} samples → {out_path}")

    with open(Path(out_dir) / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[data] Dataset ready: {n_clients} client shards in '{out_dir}/'")


# ---------------------------------------------------------------------------
# 4. CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Prepare federated keyboard corpus")
    ap.add_argument("--n_clients", type=int, default=5,
                    help="Number of simulated users (default: 5)")
    ap.add_argument("--out_dir",   default="data/clients")
    ap.add_argument("--seed",      type=int, default=42)
    args = ap.parse_args()

    corpus = download_keyboard_corpus()
    partition(corpus, n_clients=args.n_clients,
              out_dir=args.out_dir, seed=args.seed)
