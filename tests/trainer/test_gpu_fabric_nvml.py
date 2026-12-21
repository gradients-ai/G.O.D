import ctypes

import pynvml
import pytest

from trainer.monitoring import monitor


def _fake_v(state, status, health):
    def fill(handle, ref):
        info = ctypes.cast(ref, ctypes.POINTER(pynvml.c_nvmlGpuFabricInfo_v3_t)).contents
        info.state, info.status, info.healthSummary = state, status, health
        return pynvml.NVML_SUCCESS

    return fill


@pytest.fixture
def handles(monkeypatch):
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", lambda i: i)


def test_completed_fabric_on_every_gpu_is_ok(monkeypatch, handles):
    monkeypatch.setattr(pynvml, "nvmlDeviceGetGpuFabricInfoV", _fake_v(3, 0, 1))
    assert monitor._gpu_fabric_ok(4) is True


def test_not_started_fabric_is_not_ok(monkeypatch, handles):
    monkeypatch.setattr(pynvml, "nvmlDeviceGetGpuFabricInfoV", _fake_v(1, 0, 0))
    assert monitor._gpu_fabric_ok(4) is False


def test_unhealthy_fabric_is_not_ok(monkeypatch, handles):
    monkeypatch.setattr(pynvml, "nvmlDeviceGetGpuFabricInfoV", _fake_v(3, 0, 2))
    assert monitor._gpu_fabric_ok(4) is False


def test_falls_back_to_the_legacy_call(monkeypatch, handles):
    def v_missing(handle, ref):
        raise pynvml.NVMLError(pynvml.NVML_ERROR_FUNCTION_NOT_FOUND)

    def legacy(handle, ref):
        info = ctypes.cast(ref, ctypes.POINTER(pynvml.c_nvmlGpuFabricInfo_t)).contents
        info.state, info.status = 3, 0
        return pynvml.NVML_SUCCESS

    monkeypatch.setattr(pynvml, "nvmlDeviceGetGpuFabricInfoV", v_missing)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetGpuFabricInfo", legacy)
    assert monitor._gpu_fabric_ok(2) is True


def test_not_supported_is_unknown(monkeypatch, handles):
    def not_supported(handle, ref):
        raise pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED)

    monkeypatch.setattr(pynvml, "nvmlDeviceGetGpuFabricInfoV", not_supported)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetGpuFabricInfo", not_supported)
    assert monitor._gpu_fabric_ok(2) is None


def test_unexpected_error_does_not_escape(monkeypatch, handles):
    def broken(handle, ref):
        raise TypeError("boom")

    monkeypatch.setattr(pynvml, "nvmlDeviceGetGpuFabricInfoV", broken)
    assert monitor._gpu_fabric_ok(2) is None
    assert monitor._gpu_fabric_ok(0) is None
