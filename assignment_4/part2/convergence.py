"""Train the shared Part 1 model through a reproducible training-loss plateau."""

from dataclasses import dataclass
from math import isfinite
from statistics import mean
from time import perf_counter

from part1.errors import NonFiniteFit
from part1.ga import validate
from part1.model import batches, evaluate, network, torch


@dataclass(frozen=True)
class StopRule:
    minimum_epochs: int
    window: int
    relative_tolerance: float
    patience: int
    initial_cap: int
    hard_cap: int
    absolute_tolerance: float = 0.0

    def __post_init__(self):
        if not (1 <= self.window and 2 * self.window <= self.minimum_epochs <= self.initial_cap <= self.hard_cap):
            raise ValueError("Require two full windows before the minimum epoch and ordered caps")
        if self.patience < 1 or not 0 < self.relative_tolerance < 1 or self.absolute_tolerance < 0:
            raise ValueError("Invalid plateau tolerance or patience")

    def observe(self, losses, previous_streak):
        if len(losses) < self.minimum_epochs:
            return None, 0
        prior = mean(losses[-2 * self.window:-self.window])
        recent = mean(losses[-self.window:])
        difference = prior - recent
        relative_change = difference / max(abs(prior), 1e-12)
        tolerance = max(self.absolute_tolerance, self.relative_tolerance * abs(prior))
        streak = previous_streak + 1 if abs(difference) <= tolerance else 0
        return {"prior_mean": prior, "recent_mean": recent, "relative_change": relative_change,
                "absolute_change": difference, "tolerance": tolerance}, streak


def fit(genes, fitting, validation, protocol, device, rule, *, extra_epochs=0, shuffle_seed=None,
        score_epochs=()):
    validate(genes)
    batch_size, activation = genes
    model = network(activation, protocol).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=protocol.learning_rate)
    shuffle = torch.Generator().manual_seed(protocol.seed + 1 if shuffle_seed is None else shuffle_seed)
    loss_fn = torch.nn.CrossEntropyLoss()
    x, y = fitting
    history, losses = [], []
    checkpoints = []
    streak, updates = 0, 0
    cap_event = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()

    def step():
        nonlocal updates
        model.train()
        order = torch.randperm(len(x), generator=shuffle).to(device)
        epoch_loss = torch.zeros((), device=device)
        for idx in batches(order, batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() * len(idx)
            updates += 1
        mean_loss = epoch_loss.item() / len(x)
        if not isfinite(mean_loss):
            raise NonFiniteFit("training_loss", epoch=len(losses) + 1, updates=updates)
        losses.append(mean_loss)
        return {"epoch": len(losses), "updates": updates, "mean_loss": mean_loss, "last_batch_size": len(idx)}

    for epoch in range(1, rule.hard_cap + 1):
        row = step()
        window, streak = rule.observe(losses, streak)
        history.append({**row, "window": window, "plateau_streak": streak})
        if epoch in score_epochs:
            metrics = evaluate(model, validation, protocol.eval_batch, epoch=epoch, updates=updates)
            checkpoints.append({"epoch": epoch, "updates": updates, "validation": metrics})
        if streak >= rule.patience:
            break
        if epoch == rule.initial_cap:
            cap_event = history[-1].copy()

    converged = streak >= rule.patience
    stop_metrics = evaluate(model, validation, protocol.eval_batch, epoch=len(history), updates=updates)
    record = {
        "epochs": len(history), "updates": updates, "epoch_log": history,
        "stop_reason": "plateau" if converged else "unresolved_at_hard_cap",
        "converged": converged, "initial_cap_event": cap_event, "stop_loss": losses[-1],
        "stop_window_loss": mean(losses[-rule.window:]), "validation": stop_metrics,
        "score": stop_metrics["macro_f1"] if converged else None,
        "capped_score": None if converged else stop_metrics["macro_f1"],
        "seconds": perf_counter() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    if score_epochs:
        record["checkpoints"] = checkpoints
    if extra_epochs:
        continuation = [step() for _ in range(extra_epochs)]
        final_metrics = evaluate(model, validation, protocol.eval_batch, epoch=len(losses), updates=updates)
        final_loss = mean(losses[-rule.window:])
        record["continuation"] = {
            "epochs": extra_epochs, "epoch_log": continuation, "final_loss": losses[-1],
            "final_window_loss": final_loss, "validation": final_metrics,
            "macro_f1_change": final_metrics["macro_f1"] - stop_metrics["macro_f1"],
            "relative_window_loss_change": (final_loss - record["stop_window_loss"]) / record["stop_window_loss"],
        }
    return record
