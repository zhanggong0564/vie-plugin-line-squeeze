"""Pure domain rules and two-stage LineSqueezeService tests."""

from pathlib import Path
import os
import runpy
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from Cython import Build
import numpy as np
import pytest
import setuptools

from schemas.data_base import InputParamsBusiness
from schemas.exceptions import ModelInferenceError, ProductNotRegisteredError
from schemas.inference_context import InferenceContext
from services.base import Detection, DetectionResult, xyxy_region
from services.inference import TensorInfo, YoloDetector
from services.scenario_registry import scenario_registry
from vie_plugin_line_squeeze import service
from vie_plugin_line_squeeze.rules import (
    CLASS_NAMES,
    VerifyLineSequenceUtils,
    check_infos,
)


class _FakeDetRunner:
    input_infos = (TensorInfo("images", (1, 3, 64, 64), "tensor(float)"),)
    output_infos = (TensorInfo("output0", (1, 6, 3), "tensor(float)"),)
    providers = ("CPUExecutionProvider",)

    def __init__(self, output: np.ndarray | None = None):
        self.output = (
            output if output is not None else np.zeros((1, 6, 3), dtype=np.float32)
        )
        self.closed = 0

    def run(self, inputs):
        return [self.output]

    def close(self):
        self.closed += 1


class _FakeOcrRunner:
    input_infos = (TensorInfo("x", ("batch", 3, 48, "w"), "tensor(float)"),)
    output_infos = (TensorInfo("out", ("batch", "t", 10), "tensor(float)"),)
    providers = ("CPUExecutionProvider",)

    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


def _fake_settings() -> MagicMock:
    settings = MagicMock()
    settings.ONNX_REQUIRE_CUDA = False
    settings.ORT_CUDA_DEVICE_ID = 0
    settings.ORT_CUDNN_CONV_ALGO_SEARCH = "HEURISTIC"
    settings.ORT_ARENA_EXTEND_STRATEGY = "kSameAsRequested"
    settings.ORT_CUDA_MEM_LIMIT_GB = 0.0
    return settings


def test_check_infos_visual_similar_correction():
    assert check_infos(["S", "l", "b", "3"]) == ["5", "1", "6", "3"]
    assert check_infos(["O"]) == ["O"]


def test_verify_line_sequence_correct_and_wrong_order():
    v = VerifyLineSequenceUtils(3, verify_dc=True)
    assert v.verify_line_sequence(["1", "2", "3"], 3) == [True, True, True]
    assert v.verify_line_sequence(["2", "1", "3"], 3) == [False, False, True]


def test_service_registers_initializes_yolo_and_closes_idempotently(monkeypatch):
    det_runner = _FakeDetRunner()
    ocr_runner = _FakeOcrRunner()
    ocr_mock = MagicMock()
    monkeypatch.setattr(
        "services.inference.group.create_inference_runner",
        lambda spec, _opts, **_kw: det_runner if spec.model_role == "detection" else ocr_runner,
    )
    monkeypatch.setattr(service, "LineSqueezeTextRecognizer", lambda path, runner: ocr_mock)

    assert scenario_registry.snapshot()["line_squeeze"] is service.LineSqueezeService
    svc = service.LineSqueezeService(_fake_settings())
    assert isinstance(svc.detector, YoloDetector)
    assert svc.detector.class_names == CLASS_NAMES
    assert svc.ocr is ocr_mock

    svc.close()
    svc.close()
    assert det_runner.closed == 1
    assert ocr_runner.closed == 1


def test_init_failure_rolls_back_created_runners(monkeypatch):
    det_runner = _FakeDetRunner()
    ocr_runner = _FakeOcrRunner()
    monkeypatch.setattr(
        "services.inference.group.create_inference_runner",
        lambda spec, _opts, **_kw: det_runner if spec.model_role == "detection" else ocr_runner,
    )
    monkeypatch.setattr(
        service,
        "LineSqueezeTextRecognizer",
        MagicMock(side_effect=RuntimeError("ocr failed")),
    )

    with pytest.raises(ModelInferenceError, match="line_squeeze 模型加载失败"):
        service.LineSqueezeService(_fake_settings())
    assert det_runner.closed == 1
    assert ocr_runner.closed == 1


def test_unregistered_product_raises():
    svc = object.__new__(service.LineSqueezeService)
    ctx = InferenceContext(
        image=np.zeros((40, 40, 3), np.uint8),
        h=40,
        w=40,
        product_type="不存在型号",
    )
    ctx.raw_result = DetectionResult()
    with pytest.raises(ProductNotRegisteredError) as ei:
        svc.business_post_process(ctx)
    assert ei.value.context.get("scenario") == "line_squeeze"


def test_service_batches_dc_and_fu_and_builds_mom_contract():
    svc = object.__new__(service.LineSqueezeService)
    svc.ocr = MagicMock()
    svc.ocr.predict.side_effect = [
        [SimpleNamespace(text=f"AA{i}", score=0.9) for i in range(1, 8)],
    ]
    detections = [
        Detection(xyxy_region([i * 10, 0, i * 10 + 8, 40]), 0.9, 1, "dc_line")
        for i in range(7)
    ]
    svc.detector = MagicMock()
    svc.detector.infer.return_value = DetectionResult(detections=detections)
    svc._runner_groups = []

    res = svc.detect(
        InputParamsBusiness(
            image=np.zeros((50, 100, 3), dtype=np.uint8),
            product_type="七路无熔丝盒无磁环",
        )
    )
    out = res.to_dict()
    assert out["status"] == "true"
    assert out["index"] == 0
    assert len(out["detailList"]) == 7
    assert all(item["scene"] == "dc" for item in out["detailList"])


def test_service_rejects_empty_roi_after_clipping():
    svc = object.__new__(service.LineSqueezeService)
    svc.ocr = MagicMock()
    ctx = InferenceContext(
        image=np.zeros((20, 20, 3), dtype=np.uint8),
        h=20,
        w=20,
        product_type="七路无熔丝盒无磁环",
    )
    ctx.raw_result = DetectionResult(
        detections=[Detection(xyxy_region([0, 0, 5, 5]), 0.9, 1, "dc_line")]
    )
    with pytest.raises(ModelInferenceError, match="ROI"):
        svc.business_post_process(ctx)
    svc.ocr.predict.assert_not_called()


def test_editable_install_does_not_build_source_extensions(monkeypatch):
    plugin_root = Path(__file__).resolve().parents[1]
    setup_kwargs = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: setup_kwargs.update(kwargs))
    monkeypatch.setattr(
        Build,
        "cythonize",
        lambda *_args, **_kwargs: pytest.fail("editable install must not cythonize"),
    )
    monkeypatch.setattr("sys.argv", ["setup.py", "editable_wheel"])
    monkeypatch.chdir(plugin_root)

    runpy.run_path(str(plugin_root / "setup.py"), run_name="__build_contract__")
    assert setup_kwargs["ext_modules"] == []


def test_production_modules_import_without_paddleocr():
    script = """
import importlib.abc, sys
class BlockPaddleOCR(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'paddleocr' or fullname.startswith('paddleocr.'):
            raise ModuleNotFoundError('blocked paddleocr import')
        return None
sys.meta_path.insert(0, BlockPaddleOCR())
import vie_plugin_line_squeeze.plugin
assert 'paddleocr' not in sys.modules
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = "../..:."
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=os.path.dirname(__file__) + "/..",
        env=env,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
