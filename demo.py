"""
demo.py  —  Interactive keyboard autocomplete demo

Run this after training:
    python demo.py

Simulates a phone keyboard bar that shows 3 word predictions.
"""

from __future__ import annotations
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from model import predict_next_words


def load_model(ckpt_dir: str = "checkpoints"):
    hf_path = Path(ckpt_dir) / "latest_hf"
    if not hf_path.exists():
        print(f"[demo] No checkpoint in {hf_path}. Using base DistilGPT-2.")
        hf_path = "distilgpt2"

    tokenizer = AutoTokenizer.from_pretrained(str(hf_path))
    model     = AutoModelForCausalLM.from_pretrained(str(hf_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device), tokenizer, device


def print_keyboard_bar(words: list[str]):
    """Render a simple 3-word keyboard suggestion bar."""
    bar = "  │ " + "  │  ".join(f"{w:<12}" for w in words[:3]) + " │"
    border = "  " + "─" * (len(bar) - 2)
    print(border)
    print(bar)
    print(border)


def main():
    print("\n  ┌─────────────────────────────────────────┐")
    print("  │   Federated Keyboard — Word Predictor   │")
    print("  │   Type a phrase, see next-word hints    │")
    print("  │   (type 'quit' to exit)                 │")
    print("  └─────────────────────────────────────────┘\n")

    model, tokenizer, device = load_model()

    while True:
        try:
            prompt = input("  ✏  ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[demo] Bye!")
            sys.exit(0)

        if not prompt:
            continue
        if prompt.lower() in {"quit", "exit", "q"}:
            print("[demo] Bye!")
            break

        words = predict_next_words(model, tokenizer, prompt,
                                   top_k=3, device=device)
        if not words:
            print("  (no suggestions)\n")
        else:
            print_keyboard_bar(words)
            print()


if __name__ == "__main__":
    main()
