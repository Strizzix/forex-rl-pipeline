"""Device choice: the same code on an NVIDIA GPU (CUDA) and on the CPU."""

import torch

from encoder import device as devmod
from encoder.device import describe, device_name, resolve_device


def test_auto_follows_cuda_availability(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device(None) == torch.device("cpu")
    assert device_name("auto") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda")


def test_cuda_without_a_gpu_falls_back_to_cpu(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(devmod, "_warned", set())
    assert resolve_device("cuda") == torch.device("cpu")
    assert resolve_device("cuda:1") == torch.device("cpu")
    assert "CUDA is not available" in caplog.text
    assert resolve_device("cpu") == torch.device("cpu")


def test_missing_gpu_index_uses_the_first_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert resolve_device("cuda:3") == torch.device("cuda", 0)
    assert resolve_device("cuda:0") == torch.device("cuda", 0)


def test_describe_cpu():
    assert describe("cpu").startswith("cpu (")


def test_agent_defaults_run_on_this_machine():
    from agent.config import DEFAULT_CFG
    from agent.rainbow import RainbowAgent

    for cfg in (DEFAULT_CFG, DEFAULT_CFG["env_cfg"], DEFAULT_CFG["runner_cfg"]):
        assert cfg["device"] == "auto"
    agent = RainbowAgent(8, {"n_quantiles": 4, "hidden_dim": 8}, device="cuda")
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert agent.device == expected
    assert next(agent.online.parameters()).device.type == expected
    agent.online.sample_noise()  # noise drawn on the layers' device


def test_miopen_off_on_amd_windows(monkeypatch):
    """ROCm on Windows: MIOpen's run-time kernel compilation fails, so it is turned off."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "7.2.1", raising=False)
    monkeypatch.setattr(devmod.sys, "platform", "win32")
    monkeypatch.delenv("FOREX_MIOPEN", raising=False)
    monkeypatch.setattr(torch.backends.cudnn, "enabled", True)
    assert resolve_device("auto") == torch.device("cuda")
    assert torch.backends.cudnn.enabled is False
    monkeypatch.setenv("FOREX_MIOPEN", "1")
    resolve_device("cuda")
    assert torch.backends.cudnn.enabled is True
    # NVIDIA (no hip) and Linux keep cuDNN / MIOpen on; the CPU is untouched
    monkeypatch.delenv("FOREX_MIOPEN")
    monkeypatch.setattr(devmod.sys, "platform", "linux")
    resolve_device("cuda")
    assert torch.backends.cudnn.enabled is True
    monkeypatch.setattr(devmod.sys, "platform", "win32")
    resolve_device("cpu")
    assert torch.backends.cudnn.enabled is True
