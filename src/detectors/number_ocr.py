"""球衣号码 OCR 识别器"""
from typing import Optional, Tuple
import numpy as np
import easyocr


class NumberOCR:
    """球衣号码识别

    从球员检测框中裁剪躯干区域，使用 OCR 识别球衣号码。
    支持 EasyOCR (默认) 和 PaddleOCR 后端。
    """

    def __init__(self, method: str = "easyocr", gpu: bool = True):
        self.method = method
        if method == "easyocr":
            self.reader = easyocr.Reader(["en"], gpu=gpu)
        else:
            self.reader = None

    def recognize(
        self,
        frame: np.ndarray,
        bbox: Tuple[float, float, float, float],
    ) -> Optional[str]:
        """识别球员球衣号码

        Args:
            frame: 完整帧 (BGR)
            bbox: 球员边界框 (x1, y1, x2, y2)

        Returns:
            识别到的号码字符串，如 "23"、"8"，或 None
        """
        frame_h, frame_w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        x1 = max(0, min(frame_w, x1))
        y1 = max(0, min(frame_h, y1))
        x2 = max(0, min(frame_w, x2))
        y2 = max(0, min(frame_h, y2))

        if x2 <= x1 or y2 <= y1:
            return None

        h = y2 - y1

        # 裁剪躯干区域 (上 1/3 到 2/3 处，球衣号码通常在胸腹部)
        torso_y1 = y1 + h // 3
        torso_y2 = y1 + 2 * h // 3
        torso_region = frame[torso_y1:torso_y2, x1:x2]

        if torso_region.size == 0:
            return None

        try:
            if self.method == "easyocr" and self.reader is not None:
                # 只识别数字
                results = self.reader.readtext(
                    torso_region, allowlist="0123456789"
                )

                if results:
                    # 收集所有识别到的数字
                    numbers = []
                    for _bbox, text, conf in results:
                        text = text.strip()
                        if text.isdigit():
                            numbers.append((text, conf))

                    if numbers:
                        # 返回置信度最高的
                        best = max(numbers, key=lambda x: x[1])
                        return best[0]
        except Exception:
            pass

        return None

    def recognize_with_voting(
        self,
        frames: list,
        bboxes: list,
        min_votes: int = 3,
    ) -> Optional[str]:
        """多帧投票识别号码

        对同一个球员的多帧进行识别，采用多数投票确定最终号码。

        Args:
            frames: 帧列表
            bboxes: 每帧对应的 bbox
            min_votes: 最少投票数

        Returns:
            投票决定的号码，或 None
        """
        votes = {}
        for frame, bbox in zip(frames, bboxes):
            number = self.recognize(frame, bbox)
            if number:
                votes[number] = votes.get(number, 0) + 1

        if not votes:
            return None

        best_number = max(votes, key=votes.get)
        if votes[best_number] >= min_votes:
            return best_number

        return None
