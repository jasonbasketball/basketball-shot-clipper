"""球衣号码识别器测试"""
from pathlib import Path

import pytest
import numpy as np
from src.detectors.number_ocr import NumberOCR

# easyocr 首次初始化需联网下载模型; 离线环境跳过 (球衣识别在配置中默认关闭,
# 不在 v2.0 主链路上)
_EASYOCR_MODEL_DIR = Path.home() / ".EasyOCR" / "model"
pytestmark = pytest.mark.skipif(
    not _EASYOCR_MODEL_DIR.exists() or not any(_EASYOCR_MODEL_DIR.glob("*.pth")),
    reason="easyocr 模型未下载 (初始化需联网), 离线跳过",
)


class TestNumberOCR:
    """NumberOCR 单元测试"""

    def test_init_easyocr(self):
        """EasyOCR 初始化"""
        ocr = NumberOCR(method="easyocr")
        assert ocr.method == "easyocr"
        assert ocr.reader is not None

    def test_init_cpu(self):
        """CPU 模式初始化"""
        ocr = NumberOCR(method="easyocr", gpu=False)
        assert ocr.reader is not None

    def test_recognize_empty_region(self):
        """空区域不应识别出号码"""
        ocr = NumberOCR(method="easyocr")
        # bbox 超出帧范围
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = ocr.recognize(frame, (200, 200, 300, 300))
        assert result is None

    def test_recognize_zero_size_bbox(self):
        """零尺寸 bbox"""
        ocr = NumberOCR(method="easyocr")
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = ocr.recognize(frame, (0, 0, 0, 0))
        assert result is None

    def test_voting_empty(self):
        """空输入投票"""
        ocr = NumberOCR(method="easyocr")
        result = ocr.recognize_with_voting([], [])
        assert result is None

    def test_voting_insufficient_votes(self):
        """票数不足"""
        ocr = NumberOCR(method="easyocr")
        # 用纯色帧模拟无法识别的情况
        frames = [
            np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(5)
        ]
        bboxes = [(0, 0, 100, 100) for _ in range(5)]
        result = ocr.recognize_with_voting(frames, bboxes, min_votes=3)
        assert result is None

    def test_recognize_clamps_bbox_to_frame(self):
        """bbox 超出边界时应先裁剪到帧范围内"""
        ocr = NumberOCR(method="easyocr")
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = ocr.recognize(frame, (-10, -10, 40, 60))
        assert result is None
