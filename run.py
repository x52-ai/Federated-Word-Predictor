"""
run.py  —  Entry point for Federated Word Predictor

Workflow:
  1. (Optional) Prepare dataset:  python run.py --prepare
  2. Run FL simulation:           python run.py --rounds 5 --clients 5
  3. Interactive inference:       python run.py --predict "I want to"

The simulation uses Flower's in-process simulation engine, so no
separate server/client processes are needed — everything runs in one
Python process, which is ideal for development and research.
"""

from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Federated Next-Word Predictor  (DistilGPT-2 + Flower)"
    )
    p.add_argument("--prepare",  action="store_true",
                   help="Download and partition the keyboard dataset, then exit.")
    p.add_argument("--clients",  type=int, default=5,
                   help="Number of simulated users (default: 5)")
    p.add_argument("--rounds",   type=int, default=5,
                   help="Number of FL rounds (default: 5)")
    p.add_argument("--data_dir", default="data/clients",
                   help="Directory with client shards (default: data/clients)")
    p.add_argument("--ckpt_dir", default="checkpoints",
                   help="Where to save model checkpoints (default: checkpoints)")
    p.add_argument("--predict",  type=str, default=None,
                   help="Run inference on a text prompt using the latest checkpoint.")
    p.add_argument("--top_k",    type=int, default=5,
                   help="Number of next-word suggestions (default: 5)")
    p.add_argument("--fraction_fit", type=float, default=1.0,
                   help="Fraction of clients used per training round")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 1. Dataset preparation
# ---------------------------------------------------------------------------

def step_prepare(n_clients: int, data_dir: str) -> None:
    from prepare_dataset import download_keyboard_corpus, partition
    corpus = download_keyboard_corpus()
    partition(corpus, n_clients=n_clients, out_dir=data_dir)
    print("\n[run] Dataset ready. Run without --prepare to start FL training.")


# ---------------------------------------------------------------------------
# 2. Federated simulation
# ---------------------------------------------------------------------------

def step_train(args) -> None:
    import flwr as fl
    import torch

    meta_path = Path(args.data_dir) / "meta.json"
    if not meta_path.exists():
        sys.exit(
            f"[run] ERROR: {meta_path} not found.\n"
            "       Run  python run.py --prepare  first."
        )

    with open(meta_path) as f:
        meta = json.load(f)

    n_clients = meta["n_clients"]
    if n_clients != args.clients:
        print(f"[run] WARNING: --clients={args.clients} but meta.json has "
              f"{n_clients} shards. Using {n_clients}.")
        args.clients = n_clients

    # Tell client_fn where to find the metadata
    os.environ["FL_META_PATH"] = str(meta_path)

    from fl_client import client_fn
    from fl_server  import build_strategy

    strategy = build_strategy(
        n_clients=n_clients,
        fraction_fit=args.fraction_fit,
        checkpoint_dir=args.ckpt_dir,
    )

    print(f"\n{'='*60}")
    print(f"  Federated Word Predictor — DistilGPT-2")
    print(f"  Clients: {n_clients}  │  Rounds: {args.rounds}")
    print(f"  Device : {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print(f"{'='*60}\n")

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=n_clients,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        client_resources={
            "num_cpus": 1,
            "num_gpus": 0.0 if not torch.cuda.is_available()
                        else 1.0 / n_clients,
        },
    )

    print("\n[run] Training complete!")
    print(f"[run] Checkpoints saved in: {args.ckpt_dir}/")
    print(f"[run] HuggingFace model  : {args.ckpt_dir}/latest_hf/")
    _print_summary(history)


def _print_summary(history) -> None:
    """Print a clean table of per-round metrics."""
    hist_path = Path("checkpoints") / "training_history.json"
    if not hist_path.exists():
        return
    with open(hist_path) as f:
        rows = json.load(f)
    print("\n  Round │   Loss   │ Perplexity")
    print("  ──────┼──────────┼───────────")
    for r in rows:
        print(f"  {r['round']:5d} │ {r['loss']:8.4f} │ {r['perplexity']:10.2f}")


# ---------------------------------------------------------------------------
# 3. Inference / demo
# ---------------------------------------------------------------------------

def step_predict(prompt: str, ckpt_dir: str, top_k: int) -> None:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from utils.model import predict_next_words

    hf_path = Path(ckpt_dir) / "latest_hf"
    if not hf_path.exists():
        print("[run] No fine-tuned checkpoint found. Loading base DistilGPT-2...")
        hf_path = "distilgpt2"

    print(f"[run] Loading model from: {hf_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(hf_path))
    model     = AutoModelForCausalLM.from_pretrained(str(hf_path))

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = model.to(device)

    suggestions = predict_next_words(model, tokenizer, prompt,
                                     top_k=top_k, device=device)
    print(f"\n  Prompt    : \"{prompt}\"")
    print(f"  Keyboard suggestions:")
    for i, word in enumerate(suggestions, 1):
        print(f"    {i}. {word}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()

    if args.prepare:
        step_prepare(n_clients=args.clients, data_dir=args.data_dir)

    elif args.predict is not None:
        step_predict(args.predict, args.ckpt_dir, args.top_k)

    else:
        # Default: run FL training
        step_train(args)
