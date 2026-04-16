"""
clients/fl_client.py

Flower NumPyClient — represents a single mobile user.
Each client:
  1. Receives the global model weights from the server.
  2. Fine-tunes on its local keyboard shard for `local_epochs` passes.
  3. Sends updated weights + metrics back to the server.

Privacy note: only weight *deltas* leave the device — raw text never leaves.
"""

from __future__ import annotations
import os
import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

import flwr as fl

from model import (
    KeyboardDataset,
    get_model,
    get_tokenizer,
    get_parameters,
    set_parameters,
)


# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------

BATCH_SIZE    = 8
LOCAL_EPOCHS  = 2          # rounds of local SGD per FL round
LEARNING_RATE = 5e-5
BLOCK_SIZE    = 64         # token block length
MAX_SAMPLES   = 2_000      # cap per client to keep simulation fast


# ---------------------------------------------------------------------------
# Training / eval helpers
# ---------------------------------------------------------------------------

def train(model, loader, optimizer, scheduler, device) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels    = batch["labels"].to(device)
        outputs   = model(input_ids=input_ids, labels=labels)
        loss      = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device) -> Tuple[float, float]:
    """Returns (loss, perplexity)."""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels    = batch["labels"].to(device)
            outputs   = model(input_ids=input_ids, labels=labels)
            total_loss += outputs.loss.item()
    avg_loss = total_loss / len(loader)
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


# ---------------------------------------------------------------------------
# Flower client
# ---------------------------------------------------------------------------

class KeyboardClient(fl.client.NumPyClient):
    """
    One simulated mobile user.

    Parameters
    ----------
    client_id   : unique int 0..N-1
    data_path   : path to this client's .txt keyboard shard
    device      : 'cuda' | 'cpu'
    """

    def __init__(self, client_id: int, data_path: str, device: str = "cpu"):
        self.client_id = client_id
        self.device    = device

        print(f"[client {client_id}] Loading tokenizer & model...")
        self.tokenizer = get_tokenizer()
        self.model     = get_model().to(device)

        print(f"[client {client_id}] Building dataset from {data_path}")
        dataset = KeyboardDataset(
            data_path, self.tokenizer,
            block_size=BLOCK_SIZE, max_samples=MAX_SAMPLES
        )
        # 80/20 train/val split
        n_val   = max(1, int(0.2 * len(dataset)))
        n_train = len(dataset) - n_val
        train_ds, val_ds = torch.utils.data.random_split(
            dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(client_id)
        )
        self.train_loader = DataLoader(
            train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
        )
        self.val_loader   = DataLoader(
            val_ds,   batch_size=BATCH_SIZE, shuffle=False, drop_last=False
        )
        print(f"[client {client_id}] train={n_train}, val={n_val} samples")

    # ------------------------------------------------------------------
    # Flower interface
    # ------------------------------------------------------------------

    def get_parameters(self, config) -> List[np.ndarray]:
        return get_parameters(self.model)

    def fit(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[List[np.ndarray], int, Dict]:
        """
        Receive global weights → local fine-tune → return updated weights.
        """
        set_parameters(self.model, parameters)

        optimizer  = AdamW(self.model.parameters(), lr=LEARNING_RATE)
        total_steps = LOCAL_EPOCHS * len(self.train_loader)
        scheduler   = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, total_steps // 10),
            num_training_steps=total_steps,
        )

        for epoch in range(LOCAL_EPOCHS):
            loss = train(self.model, self.train_loader,
                         optimizer, scheduler, self.device)
            print(f"[client {self.client_id}] epoch {epoch+1}/{LOCAL_EPOCHS}"
                  f"  loss={loss:.4f}")

        return (
            get_parameters(self.model),
            len(self.train_loader.dataset),
            {"train_loss": loss},
        )

    def evaluate(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[float, int, Dict]:
        """
        Receive global weights → evaluate on local held-out data.
        """
        set_parameters(self.model, parameters)
        loss, ppl = evaluate(self.model, self.val_loader, self.device)
        print(f"[client {self.client_id}] eval  loss={loss:.4f}  ppl={ppl:.2f}")
        return loss, len(self.val_loader.dataset), {"perplexity": ppl}


# ---------------------------------------------------------------------------
# Factory used by the simulation engine
# ---------------------------------------------------------------------------

def client_fn(cid: str) -> fl.client.Client:
    """
    Called by Flower simulation to create client `cid`.
    Reads data path from environment variable set by run.py.
    """
    import json, os
    meta_path  = os.environ.get("FL_META_PATH", "data/clients/meta.json")
    with open(meta_path) as f:
        meta = json.load(f)

    idx       = int(cid)
    data_path = meta["shards"][idx]["path"]
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    client    = KeyboardClient(idx, data_path, device)
    return client.to_client()
