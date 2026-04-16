"""
utils/model.py

Central model definition shared by server and all clients.
Uses DistilGPT-2 for lightweight causal language modelling (next-word prediction).
"""

from __future__ import annotations
import collections
from typing import List, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    GPT2Config,
)


# ---------------------------------------------------------------------------
# Model / tokenizer helpers
# ---------------------------------------------------------------------------

MODEL_NAME = "distilgpt2"          # ~82 M params — fast enough for FL simulation


def get_tokenizer(model_name: str = MODEL_NAME):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token   # GPT2 has no pad token by default
    return tok


def get_model(model_name: str = MODEL_NAME) -> AutoModelForCausalLM:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    return model


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class KeyboardDataset(Dataset):
    """
    Reads a client .txt file (one message per line) and returns
    fixed-length token sequences for causal LM training.

    Each sample is (input_ids, labels) where labels = input_ids shifted
    left by 1 (standard CLM objective — predict next token at every position).
    """

    def __init__(
        self,
        file_path: str,
        tokenizer,
        block_size: int = 64,
        max_samples: Optional[int] = None,
    ):
        self.tokenizer  = tokenizer
        self.block_size = block_size
        self.examples: List[torch.Tensor] = []

        with open(file_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]

        if max_samples:
            lines = lines[:max_samples]

        # Tokenise all lines, concatenate, then chunk into blocks
        token_ids: List[int] = []
        for line in lines:
            encoded = tokenizer.encode(
                line + tokenizer.eos_token,
                add_special_tokens=False,
            )
            token_ids.extend(encoded)

        # Slide a window over the full token stream
        for i in range(0, len(token_ids) - block_size, block_size):
            chunk = token_ids[i : i + block_size + 1]   # +1 for label shift
            self.examples.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        chunk = self.examples[idx]
        x = chunk[:-1]           # input
        y = chunk[1:]            # target (next token)
        return {"input_ids": x, "labels": y}


# ---------------------------------------------------------------------------
# Flower parameter helpers (numpy ↔ torch state_dict)
# ---------------------------------------------------------------------------

import numpy as np
from collections import OrderedDict


def get_parameters(model: nn.Module) -> List[np.ndarray]:
    """Extract model weights as a list of numpy arrays."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    """Load a list of numpy arrays back into the model."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict  = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


# ---------------------------------------------------------------------------
# Inference helper — next-word prediction
# ---------------------------------------------------------------------------

def predict_next_words(
    model: nn.Module,
    tokenizer,
    prompt: str,
    top_k: int = 5,
    device: str = "cpu",
) -> List[str]:
    """
    Given a partial phrase (e.g. 'I want to'), return the top-k predicted
    next words — mimicking a keyboard autocomplete bar.
    """
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    # logits of the LAST token position
    logits = outputs.logits[0, -1, :]
    probs  = torch.softmax(logits, dim=-1)
    top    = torch.topk(probs, k=top_k * 10)    # over-fetch, then filter
    words  = []
    for token_id in top.indices.tolist():
        word = tokenizer.decode([token_id]).strip()
        # Keep only clean single words (skip sub-word tokens and punctuation)
        if word.isalpha() and word not in words:
            words.append(word)
        if len(words) == top_k:
            break
    return words
