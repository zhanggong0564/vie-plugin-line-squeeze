"""line-squeeze two-stage (YOLO + PP-OCRv5) orchestration on 2.0 local ONNX Runtime."""

from collections.abc import Sequence

import numpy as np

from schemas.data_base import DetectionItem, MessageType, MoMResult
from schemas.exceptions import ModelInferenceError, ProductNotRegisteredError
from schemas.inference_context import InferenceContext
from services.base import (
    BusinessLogicBase,
    CoordinateSpace,
    Detection,
    DetectionResult,
    OCRToken,
    PaddleCtcTextRecognizer,
    region_box,
    xyxy_region,
)
from services.inference import YoloDetector, YoloOutputSpec
from services.scenario_registry import scenario_registry
from services.vision.boxes import sort_boxes
from utils import vision_logger

from .config import LineSqueezeConfig
from .rules import CLASS_NAMES, ProductType, check_infos


def _sort_detections(detections: Sequence[Detection]) -> list[np.ndarray]:
    """Return sorted [x1, y1, x2, y2, score] arrays ordered top-to-bottom, left-to-right."""
    if not detections:
        return []
    boxes = [
        np.array([*region_box(det.region), det.score], dtype=np.float64)
        for det in detections
    ]
    sorted_boxes, _ = sort_boxes(boxes)
    return sorted_boxes


def _crop_rois(image: np.ndarray, boxes: Sequence[np.ndarray]) -> list[np.ndarray]:
    rois: list[np.ndarray] = []
    height, width = image.shape[:2]
    for box in boxes:
        x1 = max(int(box[0]), 0)
        y1 = max(int(box[1]) + 10, 0)
        x2 = min(int(box[2]), width)
        y2 = min(int(box[3]) - 10, height)
        if x2 <= x1 or y2 <= y1:
            raise ModelInferenceError(
                "line_squeeze detected ROI is empty after clipping",
                scenario="line_squeeze",
            )
        rois.append(image[y1:y2, x1:x2])
    return rois


@scenario_registry.register("line_squeeze")
class LineSqueezeService(BusinessLogicBase):
    """Detect DC/FU line ROIs via YoloDetector, recognize via PP-OCRv5, and verify sequence."""

    def _initialize_model(self, settings) -> None:
        cfg = LineSqueezeConfig()
        try:
            runners = self.load_runners("line_squeeze", cfg.runner_models())
            self.detector = YoloDetector(
                runner=runners["detection"],
                class_names=CLASS_NAMES,
                output_spec=YoloOutputSpec(class_count=len(CLASS_NAMES)),
                confidence_threshold=cfg.det_conf_threshold,
                iou_threshold=cfg.det_nms_threshold,
                output_layout="BCN",
            )
            self.ocr = PaddleCtcTextRecognizer(
                cfg.ocr_metadata_path,
                runner=runners["recognition"],
                width_mode="fixed",
                validate_runner_input=True,
            )
        except Exception as exc:
            vision_logger.error("line_squeeze 模型初始化失败: {}", exc)
            raise ModelInferenceError(
                "line_squeeze 模型加载失败",
                scenario="line_squeeze",
                original_error=str(exc),
            ) from exc

    def _recognize_group(
        self,
        image: np.ndarray,
        boxes: Sequence[np.ndarray],
    ) -> tuple[list[str], list[OCRToken]]:
        if not boxes:
            return [], []
        rois = _crop_rois(image, boxes)
        results = self.ocr.predict(rois)
        texts = [res.text[2] for res in results if len(res.text) > 2]
        tokens = [
            OCRToken(
                text=res.text,
                region=xyxy_region(box[:4].tolist(), CoordinateSpace.PIXEL),
                recognition_score=res.score,
                detection_score=float(box[4]),
            )
            for res, box in zip(results, boxes)
        ]
        return check_infos(texts), tokens

    def business_post_process(self, ctx: InferenceContext) -> None:
        product_type = ctx.product_type
        if product_type not in ProductType:
            raise ProductNotRegisteredError(
                f"产品型号 '{product_type}' 未在 line_squeeze ProductType 中注册",
                product_type=product_type,
                scenario="line_squeeze",
            )
        raw: DetectionResult = ctx.raw_result
        dc_boxes = _sort_detections(
            [det for det in raw.detections if det.class_name == "dc_line"]
        )
        fu_boxes = _sort_detections(
            [det for det in raw.detections if det.class_name == "fu_line"]
        )
        dc_res, dc_tokens = self._recognize_group(ctx.image, dc_boxes)
        fu_res, fu_tokens = self._recognize_group(ctx.image, fu_boxes)
        ctx.extra["dc_tokens"] = dc_tokens
        ctx.extra["fu_tokens"] = fu_tokens

        passed, infos = ProductType[product_type](dc_res, fu_res, dc_boxes, fu_boxes)
        ctx.result = MoMResult(
            detailList=[DetectionItem(**info) for info in infos],
            status=passed,
            message=MessageType.SUCCESS.value if passed else MessageType.FAIL.value,
        )

    def close(self) -> None:
        self.ocr = None
        super().close()
