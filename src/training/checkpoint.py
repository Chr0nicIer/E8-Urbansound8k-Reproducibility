"""Checkpoint I/O and state capture for PyTorch and the original optimizer."""

import os
import random
from collections import OrderedDict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch


def atomic_torch_save(value: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, destination)


def random_states() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_random_states(states: dict[str, Any]) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if torch.cuda.is_available() and states.get("cuda"):
        torch.cuda.set_rng_state_all(states["cuda"])


def compatible_lookahead(base_optimizer, alpha, k):
    from src.pinned_original import ensure_original_on_path

    ensure_original_on_path()
    from optimizer.lookahead import Lookahead

    optimizer = Lookahead(base_optimizer, alpha=alpha, k=k)
    for name in (
        "_optimizer_step_pre_hooks",
        "_optimizer_step_post_hooks",
        "_optimizer_state_dict_pre_hooks",
        "_optimizer_state_dict_post_hooks",
        "_optimizer_load_state_dict_pre_hooks",
        "_optimizer_load_state_dict_post_hooks",
    ):
        setattr(optimizer, name, OrderedDict())
    return optimizer


def capture_optimizer_state(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    state = optimizer.state_dict()
    # Use parameter indices instead of process-specific tensor IDs.
    state["slow_state"] = torch.optim.Optimizer.state_dict(optimizer)["state"]
    return {
        "optimizer_state": state,
        "indexed_lookahead_state": True,
        "base_optimizer_buffer": cast(Any, optimizer).base_optimizer.buffer,
    }


def restore_optimizer_state(optimizer: torch.optim.Optimizer, checkpoint: dict[str, Any], path: Path) -> None:
    state = dict(checkpoint["optimizer_state"])
    if not checkpoint.get("indexed_lookahead_state"):
        slow = state.get("slow_state")
        if slow:
            indices = [index for group in state["param_groups"] for index in group["params"]]
            parameters = [param for group in optimizer.param_groups for param in group["params"]]
            if len(slow) != len(indices) or len(indices) != len(parameters) or any(
                item["slow_buffer"].shape != param.shape
                for item, param in zip(slow.values(), parameters)
            ):
                raise ValueError(f"Cannot map legacy Lookahead buffers in {path}")
            state["slow_state"] = dict(zip(indices, slow.values()))
    optimizer.load_state_dict(state)
    if "base_optimizer_buffer" in checkpoint:
        cast(Any, optimizer).base_optimizer.buffer = checkpoint["base_optimizer_buffer"]
