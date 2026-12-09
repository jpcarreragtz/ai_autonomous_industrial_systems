"""Team model for Reactor R-201: GRU sequence-to-sequence forecaster.

This is the model the ASTOM team delivered for the CSTR forecasting project.
The model class and the training loop below are copied unchanged from the
team notebook (``notebooks/team_attention_gru_blend.ipynb``, run by Tomas
Payro), so that the result can be re-run from a plain script and checked.
Only the code around them (data setup, saving results, the comparison with
the numbers recorded in the notebook) was added for this repository.

What the model does, in plain words:

* An *encoder* GRU reads the last 60 minutes of the six measured signals,
  one minute at a time, and compresses them into a "memory" vector
  (64 numbers). GRU = Gated Recurrent Unit, a recurrent neural network cell
  that learns what to keep and what to forget as it moves through time.
* A *decoder* GRU starts from that memory and steps through the announced
  30-minute control plan (feed fraction and coolant setpoint), minute by
  minute.
* The forecast for +1, +5, +15 and +30 minutes is read from the decoder at
  those minutes. The last measured values are also given to the output layer
  (the "anchor"), so the network can learn "current value plus a correction".
* Three copies are trained with different random seeds and their forecasts
  are averaged. The team fixed this choice before looking at any scores.

Run (after ``python setup_course_files.py`` has fetched the course kit)::

    python gru_seq2seq.py

It prints a comparison with the notebook's recorded numbers and exits with
code 1 if the result moved by more than the stated tolerance.
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from cstr_project.data import (
        SequenceStandardizer,
        build_windows,
        load_cstr,
    )
    from cstr_project.metrics import metric_table, operator_metrics, overall_nrmse
except ModuleNotFoundError as error:  # the course kit is not in this repo
    raise SystemExit(
        "The course starter kit is missing. From the repository root run:\n"
        "    python setup_course_files.py\n"
        f"(original error: {error})"
    )

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"

# Numbers recorded in the team notebook (cell output of the GRU run).
NOTEBOOK_SEED_SCORES = {2026: 0.09146, 2027: 0.09154, 2028: 0.09149}
NOTEBOOK_SEED_MEAN = 0.09113
NOTEBOOK_B30_NRMSE = 0.1499
NOTEBOOK_EVENT_NRMSE = 0.0916
TOLERANCE = 0.002  # training on another machine may differ in the last digits

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------- data setup
# Same steps as the setup cell of the course notebook: windows are built
# inside each run (never across two runs) and every scaling number comes from
# the training split only.
cstr = load_cstr()
train_frame = cstr.train
validation_frame = cstr.validation
train = build_windows(train_frame)
validation = build_windows(validation_frame)
standardizer = SequenceStandardizer.fit(train_frame)

train_past = standardizer.transform_past(train.past)
train_future = standardizer.transform_future_controls(train.future_controls)
validation_past = standardizer.transform_past(validation.past)
validation_future = standardizer.transform_future_controls(
    validation.future_controls
)
y_train = standardizer.transform_targets(train.targets).reshape(
    len(train.past), -1
)


# ------------------------------------------- model (verbatim from the notebook)
class GRUSeq2SeqForecaster(nn.Module):
    """
    Encoder GRU reads the 60-min history; its final state seeds a
    decoder GRU that steps through the 30-min control plan. Horizon
    predictions are read from the decoder at minutes +1, +5, +15, +30.
    The head also receives the last observed measurements (anchor),
    so it can learn persistence-plus-correction behaviour.
    """

    def __init__(self, hidden_size=64, dropout=0.1):
        super().__init__()
        self.encoder = nn.GRU(6, hidden_size, batch_first=True)
        self.decoder = nn.GRU(2, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + 6, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2),
        )

    def forward(self, past, future):
        _, encoder_state = self.encoder(past)              # (1, batch, H)
        decoder_output, _ = self.decoder(future, encoder_state)
        # rows 0..29 = minutes +1..+30  ->  indices for 1, 5, 15, 30 min
        horizon_states = decoder_output[:, [0, 4, 14, 29], :]  # (batch, 4, H)
        anchor = past[:, -1, :].unsqueeze(1).expand(-1, 4, -1) # (batch, 4, 6)
        combined = torch.cat([horizon_states, anchor], dim=-1)
        output = self.head(combined)                        # (batch, 4, 2)
        return output.reshape(past.shape[0], 8)             # [B1,T1,...,B30,T30]


# --------------------------------- training loop (verbatim from the notebook)
GRU_SEEDS = (2026, 2027, 2028)  # set to (2026,) if short on time
GRU_MAX_EPOCHS = 100
GRU_PATIENCE = 15
GRU_LR = 8e-4
GRU_WEIGHT_DECAY = 1e-4
GRU_CONFIG = {"hidden_size": 64, "dropout": 0.1}


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_gru_loader(past, future, targets, *, shuffle, seed):
    dataset = TensorDataset(
        torch.tensor(np.asarray(past), dtype=torch.float32),
        torch.tensor(np.asarray(future), dtype=torch.float32),
        torch.tensor(np.asarray(targets), dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(dataset, batch_size=512, shuffle=shuffle, generator=generator)


@torch.no_grad()
def predict_gru_scaled(model, past, future):
    dataset = TensorDataset(
        torch.tensor(np.asarray(past), dtype=torch.float32),
        torch.tensor(np.asarray(future), dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=512, shuffle=False)
    model.eval()
    batches = []
    for past_batch, future_batch in loader:
        batches.append(
            model(past_batch.to(device), future_batch.to(device)).cpu().numpy()
        )
    result = np.concatenate(batches, axis=0).astype(np.float32)
    if result.shape != (len(past), 8):
        raise ValueError(f"Expected {(len(past), 8)}, got {result.shape}")
    return result


def quick_overall_score(scaled_prediction):
    physical = standardizer.inverse_targets(
        np.asarray(scaled_prediction, dtype=np.float32).reshape(-1, 4, 2)
    )
    table = metric_table(
        validation.targets, physical, standardizer.target_std, validation.event_mask
    )
    return float(overall_nrmse(table))


def train_one_gru(seed, y_validation):
    set_all_seeds(seed)
    train_loader = make_gru_loader(
        train_past, train_future, y_train, shuffle=True, seed=seed
    )
    validation_loader = make_gru_loader(
        validation_past, validation_future, y_validation, shuffle=False, seed=seed
    )
    model = GRUSeq2SeqForecaster(**GRU_CONFIG).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=GRU_LR, weight_decay=GRU_WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=5e-5
    )
    loss_function = nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, GRU_MAX_EPOCHS + 1):
        model.train()
        train_sum = 0.0
        for past_batch, future_batch, target_batch in train_loader:
            past_batch = past_batch.to(device)
            future_batch = future_batch.to(device)
            target_batch = target_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(past_batch, future_batch), target_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_sum += loss.item() * len(past_batch)
        train_loss = train_sum / len(train_past)

        model.eval()
        validation_sum = 0.0
        with torch.no_grad():
            for past_batch, future_batch, target_batch in validation_loader:
                predictions = model(past_batch.to(device), future_batch.to(device))
                validation_sum += (
                    loss_function(predictions, target_batch.to(device)).item()
                    * len(past_batch)
                )
        validation_loss = validation_sum / len(validation_past)
        scheduler.step(validation_loss)
        learning_rate = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "seed": seed,
                "epoch": epoch,
                "train_mse": train_loss,
                "validation_mse": validation_loss,
                "learning_rate": learning_rate,
            }
        )
        print(
            f"Seed {seed} | Epoch {epoch:03d} | train {train_loss:.5f} "
            f"| validation {validation_loss:.5f} | lr {learning_rate:.6f}"
        )

        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= GRU_PATIENCE:
                print(f"Early stopping seed {seed} at epoch {epoch} "
                      f"(best epoch {best_epoch}).")
                break

    seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    model.eval()
    return {
        "seed": seed,
        "model": model,
        "state": best_state,
        "history": history,
        "seconds": seconds,
        "best_epoch": best_epoch,
        "best_validation_mse": best_loss,
    }


# ------------------------------------------------------------------ run + check
def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    y_validation = standardizer.transform_targets(validation.targets).reshape(
        len(validation.past), -1
    )

    runs = []
    predictions_by_seed = {}
    histories = []
    training_seconds = 0.0
    for seed in GRU_SEEDS:
        print("=" * 60)
        run = train_one_gru(seed, y_validation)
        runs.append(run)
        predictions_by_seed[seed] = predict_gru_scaled(
            run["model"], validation_past, validation_future
        )
        histories.extend(run["history"])
        training_seconds += run["seconds"]

    # The committed candidate is the average of the three seeds.
    mean_scaled = np.mean(
        np.stack(list(predictions_by_seed.values()), axis=0), axis=0
    ).astype(np.float32)
    physical = standardizer.inverse_targets(mean_scaled.reshape(-1, 4, 2))
    table = metric_table(
        validation.targets, physical, standardizer.target_std, validation.event_mask
    )
    warnings = operator_metrics(validation.targets, physical)

    seed_scores = {
        seed: quick_overall_score(prediction)
        for seed, prediction in predictions_by_seed.items()
    }
    mean_score = float(overall_nrmse(table))
    event_score = float(overall_nrmse(table, event_only=True))
    b30 = float(
        table.loc[
            (table["horizon_min"] == 30)
            & (table["target"] == "concentration_B_mol_L"),
            "nrmse",
        ].iloc[0]
    )

    table.to_csv(OUTPUT_DIR / "team_gru_validation_metrics.csv", index=False)
    warnings.to_csv(OUTPUT_DIR / "team_gru_warning_metrics.csv", index=False)
    pd.DataFrame(histories).to_csv(
        OUTPUT_DIR / "team_gru_training_history.csv", index=False
    )
    pd.DataFrame(
        [{"seed": seed, "overall_nrmse": score} for seed, score in seed_scores.items()]
        + [{"seed": "mean_of_3", "overall_nrmse": mean_score}]
    ).to_csv(OUTPUT_DIR / "team_gru_seed_scores.csv", index=False)
    # Predictions are large and can be regenerated, so they are not versioned.
    np.save(OUTPUT_DIR / "team_gru_validation_scaled.npy", mean_scaled)

    print()
    print(f"Training seconds (3 seeds): {training_seconds:.1f}")
    print(table.to_string(index=False))
    print()
    print(
        warnings[
            ["horizon_min", "event", "recall", "missed_events", "false_alarms"]
        ].to_string(index=False)
    )

    print("\n=== Check against the numbers recorded in the team notebook ===")
    checks = [
        (f"seed {seed} overall NRMSE", seed_scores[seed], NOTEBOOK_SEED_SCORES[seed])
        for seed in GRU_SEEDS
    ]
    checks += [
        ("3-seed mean overall NRMSE", mean_score, NOTEBOOK_SEED_MEAN),
        ("3-seed mean 30-minute B NRMSE", b30, NOTEBOOK_B30_NRMSE),
        ("3-seed mean event NRMSE", event_score, NOTEBOOK_EVENT_NRMSE),
    ]
    deviations = 0
    for label, got, expected in checks:
        ok = abs(got - expected) <= TOLERANCE
        deviations += 0 if ok else 1
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {label}: {got:.5f} "
            f"(notebook {expected:.5f}, difference {got - expected:+.5f})"
        )
    print(f"  -> {deviations} deviation(s) beyond +/-{TOLERANCE}")
    return 0 if deviations == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
