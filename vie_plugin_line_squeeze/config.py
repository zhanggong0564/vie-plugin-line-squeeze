"""Typed line-squeeze runtime configuration for the 2.0 ONNX Runtime plugin."""

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from services.base import SceneSettings


class LineSqueezeConfig(SceneSettings):
    """线序检测场景配置。"""

    det_model_path: str = Field(
        default="./weights/line_squeeze/det_v3.onnx",
        min_length=1,
    )
    ocr_model_path: str = Field(
        default="./weights/line_squeeze/rec_ppocrv5en_v1.onnx",
        min_length=1,
    )
    ocr_metadata_path: str = Field(
        default="./weights/common/official/PP-en_rec_ppocr_v5/inference.yml",
        min_length=1,
    )
    det_conf_threshold: float = Field(default=0.5, ge=0, le=1)
    det_nms_threshold: float = Field(default=0.5, ge=0, le=1)

    def runner_models(self) -> dict[str, str]:
        """Return role-to-ONNX path mapping for ``ScenarioBase.load_runners``."""
        return {
            "detection": self.det_model_path,
            "recognition": self.ocr_model_path,
        }

    # 在方法定义后取实际类型，兼容源码 function 和二进制 wheel 的 cyfunction。
    model_config = SettingsConfigDict(
        env_prefix="LINE_SQUEEZE_",
        env_file=".env",
        extra="ignore",
        ignored_types=(type(runner_models),),
    )


def get_weight_paths() -> list[str]:
    """列出当前场景部署需要的模型及元数据文件。"""
    settings = LineSqueezeConfig()
    return [
        settings.det_model_path,
        settings.ocr_model_path,
        settings.ocr_metadata_path,
    ]
