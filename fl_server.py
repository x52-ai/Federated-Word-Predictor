"""
server/fl_server.py

Custom Flower strategy that wraps FedAvg with:
  • Logging of per-round aggregated metrics.
  • Saving the global model checkpoint after each round.
  • Optional evaluation of the global model on a held-out server-side corpus.
"""

from __future__ import annotations
import os
import math
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import flwr as fl
from flwr.common import (
    EvaluateIns, EvaluateRes, FitIns, FitRes,
    Metrics, Parameters, Scalar, NDArrays,
    ndarrays_to_parameters, parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from model import get_model, get_tokenizer, set_parameters, get_parameters


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """
    Flower callback: aggregate per-client metrics into a single dict
    weighted by the number of samples each client reported.
    """
    if not metrics:
        return {}

    total_samples = sum(n for n, _ in metrics)
    agg: Dict[str, float] = {}

    # Collect all metric keys from any client
    all_keys = set()
    for _, m in metrics:
        all_keys.update(m.keys())

    for key in all_keys:
        weighted_sum = sum(n * m[key] for n, m in metrics if key in m)
        agg[key] = weighted_sum / total_samples

    return agg


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------

class FedAvgWithCheckpoint(FedAvg):
    """
    Extends FedAvg to:
      1. Save the aggregated global model as `checkpoints/round_N.pt` after each round.
      2. Print a clean per-round training summary.
    """

    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Pre-load a reference model so we can save HuggingFace-compatible checkpoints
        print("[server] Loading reference model for checkpointing...")
        self.tokenizer = get_tokenizer()
        self.ref_model = get_model()
        print("[server] Reference model ready.")

        self.history: List[Dict] = []

    # ------------------------------------------------------------------
    # Override aggregate_fit to add checkpoint saving
    # ------------------------------------------------------------------

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ):
        # Standard FedAvg aggregation
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )

        if aggregated_parameters is not None:
            ndarrays = parameters_to_ndarrays(aggregated_parameters)
            set_parameters(self.ref_model, ndarrays)

            # Save PyTorch checkpoint
            ckpt_path = self.checkpoint_dir / f"round_{server_round}.pt"
            import torch
            torch.save(
                {
                    "round":       server_round,
                    "state_dict":  self.ref_model.state_dict(),
                    "metrics":     aggregated_metrics,
                },
                ckpt_path,
            )
            print(f"\n[server] ✓ Round {server_round} checkpoint saved → {ckpt_path}")

            # Also save as HuggingFace model for easy inference later
            hf_path = self.checkpoint_dir / "latest_hf"
            self.ref_model.save_pretrained(str(hf_path))
            self.tokenizer.save_pretrained(str(hf_path))

        return aggregated_parameters, aggregated_metrics

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures,
    ):
        agg_loss, agg_metrics = super().aggregate_evaluate(
            server_round, results, failures
        )

        if agg_loss is not None:
            ppl = math.exp(agg_loss)
            print(f"[server] Round {server_round:02d} │ "
                  f"loss={agg_loss:.4f} │ perplexity={ppl:.2f}")
            self.history.append({
                "round":      server_round,
                "loss":       agg_loss,
                "perplexity": ppl,
            })
            # Write running history to JSON
            hist_path = self.checkpoint_dir / "training_history.json"
            with open(hist_path, "w") as f:
                json.dump(self.history, f, indent=2)

        return agg_loss, agg_metrics


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_strategy(
    n_clients: int,
    fraction_fit: float = 1.0,
    fraction_evaluate: float = 1.0,
    min_fit_clients: int = 2,
    checkpoint_dir: str = "checkpoints",
) -> FedAvgWithCheckpoint:
    """
    Returns a configured FedAvg strategy with checkpointing.

    Args:
        n_clients         : total number of simulated users
        fraction_fit      : fraction of clients selected per round for training
        fraction_evaluate : fraction selected for evaluation
        min_fit_clients   : minimum clients required to start a round
        checkpoint_dir    : where to save per-round model snapshots
    """
    # Initialise global model parameters from the pre-trained DistilGPT-2
    init_model      = get_model()
    init_parameters = ndarrays_to_parameters(get_parameters(init_model))
    del init_model   # free memory

    strategy = FedAvgWithCheckpoint(
        checkpoint_dir=checkpoint_dir,
        # Flower FedAvg kwargs
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=min_fit_clients,
        min_evaluate_clients=min_fit_clients,
        min_available_clients=n_clients,
        initial_parameters=init_parameters,
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
    )
    return strategy
