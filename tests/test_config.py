"""Configuration contract tests for the 2.0 ONNX Runtime line-squeeze plugin."""

import pytest
from pydantic import ValidationError

from vie_plugin_line_squeeze.config import LineSqueezeConfig, get_weight_paths


def test_config_defaults_and_runner_models():
    config = LineSqueezeConfig(_env_file=None)

    assert config.det_model_path == "./weights/line_squeeze/det_v3.onnx"
    assert config.ocr_model_path == "./weights/line_squeeze/rec_ppocrv5en_v1.onnx"
    assert config.runner_models() == {
        "detection": "./weights/line_squeeze/det_v3.onnx",
        "recognition": "./weights/line_squeeze/rec_ppocrv5en_v1.onnx",
    }
    assert isinstance(
        LineSqueezeConfig.runner_models,
        LineSqueezeConfig.model_config["ignored_types"],
    )
    assert get_weight_paths() == [
        "./weights/line_squeeze/det_v3.onnx",
        "./weights/line_squeeze/rec_ppocrv5en_v1.onnx",
        "./weights/common/official/PP-en_rec_ppocr_v5/inference.yml",
    ]


def test_config_reads_prefixed_environment(monkeypatch):
    monkeypatch.setenv("LINE_SQUEEZE_DET_CONF_THRESHOLD", "0.65")
    assert LineSqueezeConfig(_env_file=None).det_conf_threshold == 0.65


@pytest.mark.parametrize(
    "field,value",
    [
        ("det_model_path", ""),
        ("ocr_model_path", ""),
        ("det_conf_threshold", 1.5),
        ("det_nms_threshold", -0.1),
    ],
)
def test_config_rejects_invalid_values(field, value):
    with pytest.raises(ValidationError):
        LineSqueezeConfig(_env_file=None, **{field: value})
