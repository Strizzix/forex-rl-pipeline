"""
device.py — the torch device used by the encoder and the agent.

Everything runs on a GPU when one is available and on the CPU otherwise: NVIDIA with CUDA,
or AMD with a ROCm build of torch (which exposes the AMD GPU as "cuda"),
with the same code and the same checkpoints (they are saved from CPU copies or loaded
with ``map_location``). ``"auto"`` (or None) picks CUDA if torch sees a GPU; asking for
``"cuda"`` on a machine without one falls back to the CPU with a warning instead of
failing halfway through a run.
"""

from __future__ import annotations

import logging
import os
import sys

import torch

logger = logging.getLogger(__name__)

_warned: set[str] = set()


def _warn_once(msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        logger.warning(msg)


def is_rocm() -> bool:
    """True with an AMD ROCm build of torch (the AMD GPU shows up as "cuda")."""
    return getattr(torch.version, "hip", None) is not None


def configure_backend(dev: torch.device) -> None:
    """
    Backend switches that depend on the platform. On AMD GPUs under Windows MIOpen (the
    AMD counterpart of cuDNN, used for the convolutions and the GRU) compiles some kernels
    at run time and that compilation fails in the ROCm 7.x wheels ("'type_traits' file not
    found", miopenStatusUnknownError in the backward pass): it is turned off there and
    PyTorch uses its own kernels. FOREX_MIOPEN=1 turns it back on, FOREX_MIOPEN=0 turns it
    off anywhere.
    """
    if dev.type != "cuda":
        return
    flag = os.environ.get("FOREX_MIOPEN", "").strip()
    if flag:
        enabled = flag not in ("0", "false", "off", "no")
    else:
        enabled = not (is_rocm() and sys.platform.startswith("win"))
    if torch.backends.cudnn.enabled != enabled:
        torch.backends.cudnn.enabled = enabled
        _warn_once(
            f"[DEVICE] {'MIOpen' if is_rocm() else 'cuDNN'} "
            f"{'enabled' if enabled else 'disabled'} (FOREX_MIOPEN to change)"
        )


def resolve_device(requested=None) -> torch.device:
    """The device to use for ``requested``: None / "auto" / "cpu" / "cuda" / "cuda:N"."""
    dev = _resolve(requested)
    configure_backend(dev)
    return dev


def _resolve(requested=None) -> torch.device:
    if requested is None or str(requested).strip().lower() in ("", "auto", "none"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(requested) if not isinstance(requested, torch.device) else requested
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            _warn_once(f"[DEVICE] '{requested}' requested but CUDA is not available: using the CPU")
            return torch.device("cpu")
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            _warn_once(
                f"[DEVICE] '{requested}' requested but only {torch.cuda.device_count()} "
                "GPU(s) found: using cuda:0"
            )
            return torch.device("cuda", 0)
    return dev


def device_name(requested=None) -> str:
    """``resolve_device`` as a string, for configs that are saved to JSON."""
    return str(resolve_device(requested))


def describe(device) -> str:
    """One line for the logs: the device and, on CUDA, the GPU name and memory."""
    dev = resolve_device(device)
    if dev.type != "cuda":
        return f"{dev} ({torch.get_num_threads()} threads)"
    props = torch.cuda.get_device_properties(dev.index or 0)
    backend = f"ROCm {torch.version.hip}" if is_rocm() else f"CUDA {torch.version.cuda}"
    return f"{dev} ({props.name}, {props.total_memory / 2**30:.1f} GiB, {backend})"
