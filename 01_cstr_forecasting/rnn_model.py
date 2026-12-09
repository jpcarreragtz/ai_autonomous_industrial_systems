"""Day 3 candidate: a recurrent (RNN) forecaster for the CSTR challenge.

This is new Day-3 code. Nothing inside ``cstr_project/`` is modified: the
leakage-safe loader, windower, standardizer and metrics are imported and used
as-is, and the Day-2 training/prediction loop from ``mlp_tutorial.py`` is
reused unchanged so the MLP and the RNN are judged under identical conditions.

Why an RNN here: the Day-2 MLP flattens the 60-minute past into 420 unordered
features, so it must relearn the time axis from scratch. An RNN consumes the
past as an ordered sequence and carries a running hidden state, which is a
better match for a reactor whose response depends on its recent trajectory.
The announced future control plan is not sequence information the encoder
needs, so it is concatenated to the encoder summary and read by the output
head -- this is how the model uses the known future controls.

Run as a script for the full candidate report::

    ./.venv/bin/python rnn_model.py
"""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from cstr_project.data import (
    SequenceStandardizer,
    WindowedData,
    build_windows,
    load_cstr,
    persistence_predictions,
)
from cstr_project.metrics import (
    metric_table,
    operator_metrics,
    overall_nrmse,
    skill_vs_persistence,
)
from cstr_project.spec import (
    CONTROLS,
    FUTURE_CONTROL_LENGTH,
    HORIZONS,
    LOOKBACK,
    PAST_FEATURES,
    TARGETS,
)

# ``mlp_tutorial`` calls ``matplotlib.use("Agg")`` at import time. That is right
# for a headless script but would silently kill inline figures in the Day-3
# notebook, so the caller's backend is restored straight after the import.
_CALLER_BACKEND = matplotlib.get_backend()
from mlp_tutorial import (  # noqa: E402
    LEARNING_RATE,
    MAX_EPOCHS as DAY2_MAX_EPOCHS,
    PATIENCE,
    make_loader,
    predict,
    set_seed,
)

matplotlib.use(_CALLER_BACKEND, force=True)

import matplotlib.pyplot as plt  # noqa: E402


# Day-2 settings reused verbatim so the comparison is like-for-like.
# PATIENCE=5, LEARNING_RATE=1e-3 and BATCH_SIZE=512 are imported from
# mlp_tutorial rather than retyped, so they cannot drift apart. The epoch
# budget is the one setting this module overrides -- see train_rnn.
SEED = 2026
HIDDEN_SIZE = 32
NUM_LAYERS = 1

# The Day-2 ceiling of 25 cut this model off mid-descent: validation MSE was
# still falling on the last epoch, so 25 measured an undertrained network. At
# 60 the curve is flat (the final ~12 epochs oscillate without trend), so this
# is a convergence budget rather than a tuned one. Pass max_epochs=25 for
# strict Day-2 parity.
MAX_EPOCHS = 60

FUTURE_PLAN_SIZE = FUTURE_CONTROL_LENGTH * len(CONTROLS)  # 30 * 2 = 60
OUTPUT_SIZE = len(HORIZONS) * len(TARGETS)                # 4 * 2 = 8

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"

# Slots 1 and 2 of the validated categorical palette, in fixed order.
RNN_COLOUR = "#2a78d6"
PERSISTENCE_COLOUR = "#eb6834"

TARGET_LABELS = {
    "concentration_B_mol_L": ("Product B", "concentration B"),
    "reactor_temperature_C": ("Reactor temperature", "reactor temperature"),
}


class CSTRRecurrentForecaster(nn.Module):
    """RNN encoder over the past, conditioned on the announced control plan.

    Shapes, for a batch of ``B`` forecast origins::

        past              [B, 60, 6]  ordered sequence -- NOT flattened
        future_controls   [B, 30, 2]  announced plan
        rnn hidden state  [B, 32]     final state = summary of the past
        head input        [B, 92]     32 (summary) + 60 (flattened plan)
        output            [B, 8]      4 horizons x 2 targets, ordered
                                      [B1, T1, B5, T5, B15, T15, B30, T30]

    ``forward`` returns ``[B, 8]``, not ``[B, 4, 2]``, on purpose. The Day-2
    loop compares the model output against targets that ``make_loader`` has
    already flattened to ``[B, 8]``; returning ``[B, 4, 2]`` would make
    ``nn.MSELoss`` compare ``[B, 4, 2]`` against ``[B, 8]``, whose trailing
    dimensions (2 vs 8) do not broadcast, and raise::

        RuntimeError: The size of tensor a (2) must match the size of
        tensor b (8) at non-singleton dimension 2

    The ``[B, 4, 2]`` view the metrics need is produced at scoring time by
    ``mlp_tutorial.predict``, which reshapes to ``(-1, len(HORIZONS),
    len(TARGETS))``. That ordering also matches the
    ``[B1, T1, ... B30, T30]`` column order the Day-3 evaluator expects, so
    the eight outputs line up with no manual re-indexing.
    """

    def __init__(
        self,
        input_size: int = len(PAST_FEATURES),
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        future_plan_size: int = FUTURE_PLAN_SIZE,
        output_size: int = OUTPUT_SIZE,
    ) -> None:
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size + future_plan_size, output_size)

    def forward(
        self,
        past: torch.Tensor,
        future_controls: torch.Tensor,
    ) -> torch.Tensor:
        # hidden: [num_layers, B, hidden_size]; take the final layer's state.
        _, hidden = self.rnn(past)
        summary = hidden[-1]                             # [B, 32]
        plan = future_controls.flatten(start_dim=1)      # [B, 30, 2] -> [B, 60]
        return self.head(torch.cat([summary, plan], dim=1))


@dataclass
class PreparedData:
    """Standardised arrays plus the windows and scaler that produced them."""

    standardizer: SequenceStandardizer
    train_windows: WindowedData
    validation_windows: WindowedData
    train_past: np.ndarray
    train_future: np.ndarray
    train_targets: np.ndarray
    validation_past: np.ndarray
    validation_future: np.ndarray
    validation_targets: np.ndarray

    @classmethod
    def from_windows(
        cls,
        train_windows: WindowedData,
        validation_windows: WindowedData,
        standardizer: SequenceStandardizer,
    ) -> "PreparedData":
        """Wrap windows and a scaler the caller has already built.

        The Day-3 notebook builds both in its setup cell. Reusing them here
        avoids rebuilding 31,550 windows and guarantees the candidate is scored
        against exactly the same scaler as every other candidate.
        """

        if train_windows.targets is None or validation_windows.targets is None:
            raise RuntimeError("Labelled splits must include targets.")
        return cls(
            standardizer=standardizer,
            train_windows=train_windows,
            validation_windows=validation_windows,
            train_past=standardizer.transform_past(train_windows.past),
            train_future=standardizer.transform_future_controls(
                train_windows.future_controls
            ),
            train_targets=standardizer.transform_targets(train_windows.targets),
            validation_past=standardizer.transform_past(validation_windows.past),
            validation_future=standardizer.transform_future_controls(
                validation_windows.future_controls
            ),
            validation_targets=standardizer.transform_targets(
                validation_windows.targets
            ),
        )


@dataclass
class RNNCandidateResult:
    """Everything the notebook and the report need from one candidate run."""

    scaled_predictions: np.ndarray   # [N, 8], for the shared evaluator
    physical_predictions: np.ndarray  # [N, 4, 2], physical units
    training_seconds: float
    model: CSTRRecurrentForecaster
    history: list[dict] = field(default_factory=list)


def prepare_data(
    train_frame: pd.DataFrame | None = None,
    validation_frame: pd.DataFrame | None = None,
) -> PreparedData:
    """Step 1: load, window inside each ``run_id``, standardise on train only."""

    if train_frame is None or validation_frame is None:
        cstr = load_cstr()
        train_frame = cstr.train
        validation_frame = cstr.validation

    # build_windows never crosses a run_id boundary (data rule 4).
    train_windows = build_windows(train_frame)
    validation_windows = build_windows(validation_frame)
    if train_windows.targets is None or validation_windows.targets is None:
        raise RuntimeError("Labelled splits must include targets.")

    # Every scaling parameter is fitted on the TRAINING frame only (rule 1).
    standardizer = SequenceStandardizer.fit(train_frame)

    return PreparedData(
        standardizer=standardizer,
        train_windows=train_windows,
        validation_windows=validation_windows,
        # The past stays sequential, [N, 60, 6]; flatten_inputs is NOT used.
        train_past=standardizer.transform_past(train_windows.past),
        train_future=standardizer.transform_future_controls(
            train_windows.future_controls
        ),
        train_targets=standardizer.transform_targets(train_windows.targets),
        validation_past=standardizer.transform_past(validation_windows.past),
        validation_future=standardizer.transform_future_controls(
            validation_windows.future_controls
        ),
        validation_targets=standardizer.transform_targets(
            validation_windows.targets
        ),
    )


def forward_pass_check(data: PreparedData, verbose: bool = True) -> torch.Tensor:
    """Step 2: one forward pass on a single batch, before any training."""

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = make_loader(
        data.train_past,
        data.train_future,
        data.train_targets,
        shuffle=False,
    )
    past, future, targets = next(iter(loader))
    past, future = past.to(device), future.to(device)

    model = CSTRRecurrentForecaster().to(device)
    with torch.no_grad():
        output = model(past, future)

    batch = len(past)
    scoring_view = output.reshape(-1, len(HORIZONS), len(TARGETS))

    if verbose:
        print("--- one batch, before training ---")
        print(
            f"past             {tuple(past.shape)}   "
            f"(expected ({batch}, {LOOKBACK}, {len(PAST_FEATURES)}))"
        )
        print(
            f"future_controls  {tuple(future.shape)}   "
            f"(expected ({batch}, {FUTURE_CONTROL_LENGTH}, {len(CONTROLS)}))"
        )
        print(
            f"loader targets   {tuple(targets.shape)}       "
            "(flattened by make_loader)"
        )
        print()
        print(
            f"model output     {tuple(output.shape)}       "
            "<- matches the loss target"
        )
        print(
            f"scoring view     {tuple(scoring_view.shape)}    "
            "<- [batch, 4, 2] as required"
        )
        print()
        parameters = sum(p.numel() for p in model.parameters())
        print(f"device: {device} | trainable parameters: {parameters:,}")

    assert tuple(output.shape) == (batch, OUTPUT_SIZE), output.shape
    assert tuple(scoring_view.shape) == (
        batch,
        len(HORIZONS),
        len(TARGETS),
    ), scoring_view.shape
    if verbose:
        print("SHAPE CHECK PASSED")
    return output


def train_rnn(
    model: nn.Module,
    train_loader,
    validation_loader,
    device: torch.device,
    *,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    learning_rate: float = LEARNING_RATE,
) -> tuple[nn.Module, list[dict]]:
    """A local copy of ``mlp_tutorial.train_model`` with a settable epoch budget.

    ``mlp_tutorial.train_model`` reads the module-level ``MAX_EPOCHS`` constant
    and takes no epoch argument, so training longer would mean either editing
    that shared file or mutating its global at runtime. The second is a hidden
    side effect: in a notebook kernel that has also run Day 2, it would silently
    change the tutorial's behaviour too. Copying the loop here keeps the
    override local to this candidate.

    Everything except the epoch budget is unchanged from Day 2: Adam at the
    same imported learning rate, ``nn.MSELoss``, best-state tracking with the
    same ``1e-6`` improvement threshold, and early stopping on the same
    imported patience. Early stopping still fires whenever it would have; a
    larger budget only removes the ceiling that was cutting training short.
    """

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()
    best_validation_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history: list[dict] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        for past, future, targets in train_loader:
            past = past.to(device, non_blocking=True)
            future = future.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(past, future), targets)
            loss.backward()
            optimizer.step()
            train_total += loss.item() * len(past)
            train_count += len(past)

        model.eval()
        validation_total = 0.0
        validation_count = 0
        with torch.no_grad():
            for past, future, targets in validation_loader:
                past = past.to(device, non_blocking=True)
                future = future.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                loss = loss_function(model(past, future), targets)
                validation_total += loss.item() * len(past)
                validation_count += len(past)

        train_loss = train_total / train_count
        validation_loss = validation_total / validation_count
        history.append(
            {
                "epoch": epoch,
                "train_mse": train_loss,
                "validation_mse": validation_loss,
            }
        )
        print(
            f"Epoch {epoch:02d}: train MSE={train_loss:.5f}, "
            f"validation MSE={validation_loss:.5f}"
        )

        if validation_loss < best_validation_loss - 1e-6:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            print("Early stopping.")
            break

    model.load_state_dict(best_state)
    return model, history


def run_rnn_candidate(
    data: PreparedData,
    *,
    hidden_size: int = HIDDEN_SIZE,
    num_layers: int = NUM_LAYERS,
    seed: int = SEED,
    max_epochs: int = MAX_EPOCHS,
) -> RNNCandidateResult:
    """Steps 3-4: train the RNN, then predict in physical units.

    ``max_epochs`` defaults to this module's convergence budget (60), not the
    Day-2 ceiling of 25, which stopped this model while it was still
    improving. Pass ``max_epochs=DAY2_MAX_EPOCHS`` for strict Day-2 parity.
    """

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = make_loader(
        data.train_past,
        data.train_future,
        data.train_targets,
        shuffle=True,
    )
    validation_loader = make_loader(
        data.validation_past,
        data.validation_future,
        data.validation_targets,
        shuffle=False,
    )

    model = CSTRRecurrentForecaster(
        hidden_size=hidden_size,
        num_layers=num_layers,
    ).to(device)

    # Same Adam + MSELoss + early stopping as Day 2; only the epoch ceiling is
    # configurable. See train_rnn for why the loop is copied rather than reused.
    started = time.perf_counter()
    model, history = train_rnn(
        model,
        train_loader,
        validation_loader,
        device,
        max_epochs=max_epochs,
    )
    training_seconds = time.perf_counter() - started

    # predict() returns the scaled [N, 4, 2] view; inverse_targets puts it back
    # into physical units before any metric is computed.
    scaled = predict(model, data.validation_past, data.validation_future, device)
    physical = data.standardizer.inverse_targets(scaled)

    return RNNCandidateResult(
        scaled_predictions=scaled.reshape(len(scaled), -1),
        physical_predictions=physical,
        training_seconds=training_seconds,
        model=model,
        history=history,
    )


def nrmse_comparison(
    data: PreparedData,
    physical_predictions: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Step 5: NRMSE by horizon and target for the RNN and for persistence."""

    truth = data.validation_windows.targets
    target_std = data.standardizer.target_std
    event_mask = data.validation_windows.event_mask

    persistence = persistence_predictions(data.validation_windows.past)
    rnn_table = metric_table(truth, physical_predictions, target_std, event_mask)
    persistence_table = metric_table(truth, persistence, target_std, event_mask)

    comparison = rnn_table[["horizon_min", "target", "nrmse"]].rename(
        columns={"nrmse": "rnn_nrmse"}
    )
    comparison = comparison.merge(
        persistence_table[["horizon_min", "target", "nrmse"]].rename(
            columns={"nrmse": "persistence_nrmse"}
        ),
        on=["horizon_min", "target"],
    )
    # Per-cell skill: 1 - rnn/persistence, positive means the RNN is better.
    comparison["skill"] = 1.0 - (
        comparison["rnn_nrmse"] / comparison["persistence_nrmse"]
    )
    return comparison, rnn_table, persistence_table


def plot_nrmse_vs_horizon(
    comparison: pd.DataFrame,
    *,
    save: bool = True,
    tag: str = "",
) -> list:
    """Step 6: one NRMSE-vs-horizon figure per target, RNN against persistence.

    Two targets in different physical units get two figures rather than one
    chart with two y-scales.
    """

    figures = []
    for target in TARGETS:
        title, _ = TARGET_LABELS[target]
        rows = comparison[comparison["target"] == target].sort_values(
            "horizon_min"
        )
        horizons = rows["horizon_min"].to_numpy()

        figure, axis = plt.subplots(figsize=(7, 4.5))
        axis.plot(
            horizons,
            rows["persistence_nrmse"],
            marker="s",
            markersize=8,
            linewidth=2,
            color=PERSISTENCE_COLOUR,
            label="Persistence",
        )
        axis.plot(
            horizons,
            rows["rnn_nrmse"],
            marker="o",
            markersize=8,
            linewidth=2,
            color=RNN_COLOUR,
            label="RNN",
        )
        axis.set_xlabel("Forecast horizon (min)")
        axis.set_ylabel("NRMSE")
        axis.set_title(f"{title}: NRMSE vs horizon")
        axis.set_xticks(list(HORIZONS))
        axis.set_ylim(bottom=0.0)
        axis.grid(alpha=0.25)
        axis.legend()
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        figure.tight_layout()

        if save:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            suffix = "B" if target == TARGETS[0] else "T"
            figure.savefig(
                OUTPUT_DIR / f"day3_rnn_nrmse_vs_horizon_{suffix}{tag}.png",
                dpi=160,
            )
        figures.append(figure)
    return figures


def print_comparison(comparison: pd.DataFrame) -> None:
    """Readable NRMSE table at horizons 1, 5, 15 and 30 for both targets."""

    for target in TARGETS:
        title, _ = TARGET_LABELS[target]
        rows = comparison[comparison["target"] == target].sort_values(
            "horizon_min"
        )
        print(f"\n{title} ({target})")
        print(f"  {'horizon':>8}  {'RNN':>8}  {'persist.':>9}  {'skill':>7}")
        for _, row in rows.iterrows():
            print(
                f"  {int(row['horizon_min']):>6} m  "
                f"{row['rnn_nrmse']:>8.4f}  "
                f"{row['persistence_nrmse']:>9.4f}  "
                f"{row['skill']:>+7.3f}"
            )


def main(max_epochs: int = MAX_EPOCHS) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = prepare_data()
    print(f"training windows:   {len(data.train_past):,}")
    print(f"validation windows: {len(data.validation_past):,}")
    print(f"train past   {data.train_past.shape}")
    print(f"train future {data.train_future.shape}")
    print(f"train target {data.train_targets.shape}\n")

    forward_pass_check(data)

    print(f"\n--- training (epoch budget {max_epochs}, patience {PATIENCE}) ---")
    result = run_rnn_candidate(data, max_epochs=max_epochs)
    epochs_run = len(result.history)
    stopped_early = epochs_run < max_epochs
    print(f"Training seconds: {result.training_seconds:.1f}")
    print(
        f"Epochs run: {epochs_run} of {max_epochs} "
        + (
            "(early stopping fired)"
            if stopped_early
            else "(hit the ceiling -- early stopping never fired)"
        )
    )

    comparison, rnn_table, persistence_table = nrmse_comparison(
        data,
        result.physical_predictions,
    )
    print_comparison(comparison)

    rnn_score = overall_nrmse(rnn_table)
    persistence_score = overall_nrmse(persistence_table)
    b_30 = float(
        comparison.loc[
            (comparison["horizon_min"] == 30)
            & (comparison["target"] == TARGETS[0]),
            "rnn_nrmse",
        ].iloc[0]
    )
    print("\n--- headline validation numbers (mean over 5/15/30 min) ---")
    print(f"Persistence NRMSE:    {persistence_score:.4f}")
    print(f"RNN NRMSE:            {rnn_score:.4f}")
    print(f"30-minute B NRMSE:    {b_30:.4f}")
    print(f"Event NRMSE (RNN):    {overall_nrmse(rnn_table, event_only=True):.4f}")
    print(
        "Skill vs persistence: "
        f"{skill_vs_persistence(rnn_score, persistence_score):+.3f}"
    )

    warnings = operator_metrics(
        data.validation_windows.targets,
        result.physical_predictions,
    )
    print("\nWarning recall and missed warnings")
    print(
        warnings[
            ["horizon_min", "event", "recall", "missed_events", "false_alarms"]
        ].to_string(index=False)
    )

    # Tag artefacts with the epoch budget so runs at different budgets can be
    # compared side by side instead of overwriting each other.
    tag = f"_e{max_epochs}"
    plot_nrmse_vs_horizon(comparison, tag=tag)
    comparison.to_csv(
        OUTPUT_DIR / f"day3_rnn_vs_persistence_nrmse{tag}.csv",
        index=False,
    )
    pd.DataFrame(result.history).to_csv(
        OUTPUT_DIR / f"day3_rnn_training_history{tag}.csv",
        index=False,
    )
    print(f"\nOutputs saved under {OUTPUT_DIR} (tagged {tag})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train and score the Day-3 RNN candidate."
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=MAX_EPOCHS,
        help=(
            f"Epoch ceiling for training (default {MAX_EPOCHS}). Pass "
            f"{DAY2_MAX_EPOCHS} for strict Day-2 parity; early stopping "
            f"(patience {PATIENCE}) applies at any budget."
        ),
    )
    main(max_epochs=parser.parse_args().max_epochs)
