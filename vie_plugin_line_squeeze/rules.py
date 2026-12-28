"""Pure domain character correction and line-sequence verification rules."""

from collections.abc import Sequence

import numpy as np

from utils import vision_logger


CLASS_NAMES: tuple[str, ...] = ("fu_line", "dc_line")

VISUAL_SIMILAR_MAP: dict[str, str] = {
    "s": "5",
    "S": "5",
    "l": "1",
    "i": "1",
    "I": "1",
    "O": "0",
    "o": "0",
    "b": "6",
    "q": "9",
    "T": "1",
    "t": "1",
    "Z": "2",
    "a": "2",
    "A": "4",
    "+": "3",
    "G": "5",
    "B": "5",
}
_VALID_LINE_NUMBERS = frozenset("1234567")


def check_infos(infos: Sequence[str]) -> list[str]:
    """Correct visually similar OCR characters when mapped into valid line numbers (1-7)."""
    corrected: list[str] = []
    for char in infos:
        if char in _VALID_LINE_NUMBERS:
            corrected.append(char)
            continue
        replacement = VISUAL_SIMILAR_MAP.get(char, char)
        corrected.append(
            replacement if replacement in _VALID_LINE_NUMBERS else char
        )
    return corrected


class VerifyLineSequenceUtils:
    """Line-sequence validator for DC and FU wire groups."""

    def __init__(self, nums: int, verify_dc: bool = False, verify_fu: bool = False):
        self.nums = nums
        self.verify_dc = verify_dc
        self.verify_fu = verify_fu

    def __call__(self, dc_infos, fu_infos, sorted_dc_boxes, sorted_fu_boxes):
        res_infos: list[dict] = []
        if (len(dc_infos) not in (0, self.nums)) or (len(fu_infos) not in (0, self.nums)):
            return False, res_infos
        if self.verify_dc:
            self._append_results(
                res_infos,
                self.verify_line_sequence(dc_infos, self.nums),
                sorted_dc_boxes,
                "dc",
            )
        if self.verify_fu:
            self._append_results(
                res_infos,
                self.verify_line_sequence(fu_infos, self.nums),
                sorted_fu_boxes,
                "fu",
            )
        return all(item["status"] for item in res_infos), res_infos

    @staticmethod
    def _append_results(res_infos: list[dict], statuses, boxes, scene: str) -> None:
        if len(boxes) == 0:
            boxes = np.array([[] for _ in range(len(statuses) + 1)])
        for status, box in zip(statuses, boxes):
            res_infos.append(
                {
                    "status": status,
                    "scene": scene,
                    "coordinate": box[:4].tolist(),
                    "accuracy": float(box[4]) if len(box) != 0 else 0.0,
                }
            )

    @staticmethod
    def verify_line_sequence(infos: Sequence[str], nums: int) -> list[bool]:
        res_infos = [False] * nums
        try:
            if len(infos) != nums:
                for raw in infos:
                    res_infos[int(raw) - 1] = True
            else:
                for idx in range(nums):
                    val = int(infos[idx])
                    if (val - 1) >= nums:
                        continue
                    res_infos[val - 1] = (idx + 1) == val
        except ValueError:
            vision_logger.warning(f"verify_line_sequence error, infos: {infos}")
            return res_infos
        return res_infos


ProductType: dict[str, VerifyLineSequenceUtils] = {
    "五路有熔丝盒有磁环": VerifyLineSequenceUtils(5, verify_dc=True, verify_fu=True),
    "五路有熔丝盒无磁环": VerifyLineSequenceUtils(5, verify_dc=True, verify_fu=True),
    "六路有熔丝盒无磁环": VerifyLineSequenceUtils(6, verify_dc=True, verify_fu=True),
    "六路无熔丝盒无磁环": VerifyLineSequenceUtils(6, verify_dc=True),
    "七路无熔丝盒无磁环": VerifyLineSequenceUtils(7, verify_dc=True),
    "七路有熔丝盒无磁环": VerifyLineSequenceUtils(7, verify_dc=True, verify_fu=True),
}
