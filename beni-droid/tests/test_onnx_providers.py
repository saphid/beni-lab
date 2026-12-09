import sys
import types

import pytest

from beni_droid.voice_identity import onnx_providers


def test_prefers_coreml_on_apple_silicon(monkeypatch):
    monkeypatch.delenv("BENI_ONNX_COREML", raising=False)
    avail = ["CoreMLExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"]
    assert onnx_providers(avail) == ["CoreMLExecutionProvider", "CPUExecutionProvider"]


def test_cpu_only_when_coreml_missing_or_disabled(monkeypatch):
    monkeypatch.delenv("BENI_ONNX_COREML", raising=False)
    assert onnx_providers(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    monkeypatch.setenv("BENI_ONNX_COREML", "0")
    assert onnx_providers(["CoreMLExecutionProvider", "CPUExecutionProvider"]) == ["CPUExecutionProvider"]


def test_default_discovery_uses_onnxruntime_providers(monkeypatch):
    monkeypatch.delenv("BENI_ONNX_COREML", raising=False)
    fake = types.SimpleNamespace(get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    assert onnx_providers() == ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    fake.get_available_providers = lambda: ["CPUExecutionProvider"]
    assert onnx_providers() == ["CPUExecutionProvider"]


def test_installed_runtime_smoke():
    pytest.importorskip("onnxruntime")
    assert onnx_providers()[-1] == "CPUExecutionProvider"
