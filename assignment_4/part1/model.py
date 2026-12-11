"""Deterministic SGD and whole-partition macro-F1."""

from dataclasses import dataclass
import math
import os
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .errors import NonFiniteFit
from .ga import validate


@dataclass(frozen=True)
class Protocol:
    epochs: int
    seed: int
    hidden: int
    learning_rate: float
    eval_batch: int


def setup_device(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("CUDA requires exactly one visible scheduler-allocated GPU")
    return torch.device(device)


def network(activation, protocol):
    hidden_activation = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}[activation]
    model = nn.Sequential(nn.Linear(784, protocol.hidden), hidden_activation(), nn.Linear(protocol.hidden, 10))
    generator = torch.Generator().manual_seed(protocol.seed)
    for layer in (model[0], model[2]):
        nn.init.xavier_uniform_(layer.weight, generator=generator)
        nn.init.zeros_(layer.bias)
    return model


def tensors(x, y, device):
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def metrics_from_predictions(y, prediction):
    if len(y) == 0 or y.shape != prediction.shape or y.ndim != 1:
        raise ValueError("Expected equally sized nonempty one-dimensional predictions and labels")
    if not np.isfinite(prediction).all():
        raise NonFiniteFit("predictions")
    confusion = np.bincount(10 * y + prediction, minlength=100).reshape(10, 10)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    per_class = np.divide(2 * confusion.diagonal(), denominator, out=np.zeros(10), where=denominator != 0)
    return {"macro_f1": float(per_class.mean()), "per_class_f1": per_class.tolist(),
            "confusion_matrix": confusion.tolist(), "size": len(y)}


@torch.inference_mode()
def evaluate(model, data, batch_size, *, epoch=None, updates=None):
    model.eval()
    x, y = data
    predictions = []
    for batch in x.split(batch_size):
        logits = model(batch)
        if not torch.isfinite(logits).all().item():
            raise NonFiniteFit("evaluation_logits", epoch=epoch, updates=updates)
        predictions.append(logits.argmax(dim=1))
    return metrics_from_predictions(y.cpu().numpy(), torch.cat(predictions).cpu().numpy())


def batches(order, size):
    return order.split(size)


def train(genes, data, protocol, device, *, epoch_metrics=None, on_epoch=None):
    validate(genes)
    batch_size, activation = genes
    model = network(activation, protocol).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=protocol.learning_rate)
    x, y = data
    loss_fn = nn.CrossEntropyLoss()
    shuffle = torch.Generator().manual_seed(protocol.seed + 1)
    updates = 0
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    for epoch in range(1, protocol.epochs + 1):
        model.train()
        epoch_start = perf_counter()
        order = torch.randperm(len(x), generator=shuffle).to(device)
        epoch_loss = torch.zeros((), device=device)
        for idx in batches(order, batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() * len(idx)
            updates += 1
        training_loss = epoch_loss.item() / len(x)
        if not math.isfinite(training_loss):
            raise NonFiniteFit("training_loss", epoch=epoch, updates=updates)
        row = {"epoch": epoch, "updates": updates, "mean_loss": training_loss,
               "last_batch_size": len(idx)}
        if epoch_metrics is not None:
            row["training_macro_f1"] = evaluate(model, epoch_metrics, protocol.eval_batch,
                                                epoch=epoch, updates=updates)["macro_f1"]
        row["seconds"] = perf_counter() - epoch_start
        history.append(row)
        if on_epoch is not None:
            on_epoch(row)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return model, {"epochs": history, "updates": updates, "seconds": perf_counter() - started,
                   "peak_cuda_bytes": peak}
