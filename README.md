# Federated Word Predictor

A privacy-preserving next-word prediction system that mimics how smartphone keyboards learn from user typing behaviour — **without raw text ever leaving the device**.

Built with **Flower (flwr)**, **PyTorch**, and **DistilGPT-2**.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         FL SERVER                                │
│   • Holds global DistilGPT-2 model                              │
│   • Aggregates client weight updates via FedAvg                  │
│   • Saves checkpoint after every round                           │
└────────────────┬─────────────────────────────────────────────────┘
                 │  broadcast global weights
       ┌─────────┼─────────┐
       ▼         ▼         ▼
  ┌─────────┐ ┌─────────┐ ┌─────────┐ ... N clients
  │Client 0 │ │Client 1 │ │Client 2 │
  │sports   │ │foodie   │ │tech     │   each has a LOCAL shard
  │fan data │ │data     │ │data     │   of keyboard messages
  └────┬────┘ └────┬────┘ └────┬────┘
       │           │           │
       └─────────┬─────────────┘
                 │  send only weight deltas (never raw text)
                 ▼
          FedAvg aggregation
```

### Key properties
| Property | Detail |
|---|---|
| Model | DistilGPT-2 (82 M params, causal LM) |
| FL framework | Flower `flwr[simulation]` ≥ 1.7 |
| Aggregation | FedAvg (weighted by local dataset size) |
| Dataset | SMS Spam corpus (real mobile messages) split into N user shards |
| Heterogeneity | Each shard is persona-biased (sports, food, tech, social, work) |
| Privacy | Only weight arrays leave clients — no text transmitted |

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset

Downloads the SMS/mobile corpus from HuggingFace and splits it into client shards:

```bash
python run.py --prepare --clients 5
```

Output in `data/clients/`:
```
client_0.txt   ← sports_fan persona
client_1.txt   ← foodie persona
client_2.txt   ← tech_user persona
client_3.txt   ← social_user persona
client_4.txt   ← professional persona
meta.json      ← shard metadata
```

### 3. Run federated training

```bash
python run.py --rounds 5 --clients 5
```

Per-round output:
```
[server] Round 01 │ loss=3.4821 │ perplexity=32.54
[server] ✓ Round 1 checkpoint saved → checkpoints/round_1.pt
...
```

### 4. Interactive keyboard demo

```bash
python demo.py
```

```
  ✏  I want to
  ──────────────────────────────
  │ go            │ be      │ see │
  ──────────────────────────────
```

### 5. One-shot prediction

```bash
python run.py --predict "can you please" --top_k 5
```

---

## Configuration

| Flag | Default | Description |
|---|---|---|
| `--clients` | 5 | Number of simulated users |
| `--rounds` | 5 | FL training rounds |
| `--fraction_fit` | 1.0 | Fraction of clients per round |
| `--top_k` | 5 | Suggestions in `--predict` mode |
| `--data_dir` | `data/clients` | Client shard directory |
| `--ckpt_dir` | `checkpoints` | Checkpoint output directory |

---

## Project Structure

```
federated_word_predictor/
├── run.py                      # Main entry point
├── demo.py                     # Interactive keyboard demo
├── requirements.txt
├── data/
│   ├── prepare_dataset.py      # Download + partition corpus
│   └── clients/                # Generated shard files
│       ├── client_0.txt
│       ├── ...
│       └── meta.json
├── utils/
│   └── model.py                # Model, tokenizer, dataset class, inference
├── clients/
│   └── fl_client.py            # Flower NumPyClient (one per user)
├── server/
│   └── fl_server.py            # FedAvg strategy + checkpointing
└── checkpoints/
    ├── round_1.pt              # PyTorch checkpoint per round
    ├── ...
    ├── latest_hf/              # HuggingFace-compatible model
    └── training_history.json
```

---

## How Federated Learning Works Here

```
Round N:
  1. Server broadcasts current global model weights to all clients.
  2. Each client loads its LOCAL shard of keyboard data.
  3. Each client runs LOCAL_EPOCHS=2 of AdamW fine-tuning.
  4. Client sends back the UPDATED WEIGHTS (not data) to the server.
  5. Server runs FedAvg: new_weights = Σ(n_i / N_total) × client_i_weights
  6. Global model is updated. Checkpoint saved.
```

The raw SMS/keyboard text **never** leaves the client — only floating-point weight arrays are transmitted, making this approach privacy-respecting by design.

---

## Extending

- **Add differential privacy**: wrap the strategy with `DPFedAvgFixed` from `flwr` or use `opacus` on the client side.
- **More clients**: just increase `--clients` and re-run `--prepare`.
- **Different model**: change `MODEL_NAME = "gpt2"` in `utils/model.py` for a larger model.
- **Real devices**: replace `fl.simulation.start_simulation` in `run.py` with `fl.server.start_server` + per-device `fl.client.start_client` calls.
