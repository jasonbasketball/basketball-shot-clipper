"""轻量 YOLO ONNX 推理 (无需 torch)。

用于进球检测的辅助验证: 篮筐定位 + 球/筐沿验证。
仅依赖 onnxruntime + numpy + cv2, 适合打进安装包。

导出模型 (imgsz=480, opset=12):
- hoop_yolo11n.onnx  : {0: Basketball, 1: Basketball Hoop}
- ball_rich_yolo11s.onnx: {0: ball-in-basket, 1: ball_vis_full, 2: ball_vis_partial,
  3: ball_vis_visible, 4: number, 5: player, 6: player-in-possession,
  7: player-jump-shot, 8: player-layup-dunk, 9: player-shot-block,
  10: referee, 11: rim}
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass
class Detection:
    cls: int
    cls_name: str
    conf: float
    box: Tuple[float, float, float, float]  # x1,y1,x2,y2 原图坐标


class OnnxYolo:
    """YOLOv8/YOLO11 ONNX 检测器 (输出 [1, 4+nc, anchors], cxcywh)。"""

    def __init__(self, model_path: str, class_names: Sequence[str], imgsz: int = 480,
                 conf: float = 0.25, iou: float = 0.55):
        import onnxruntime as ort
        providers = ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.class_names = list(class_names)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

    # ---- 预处理: letterbox ----
    def _preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        h0, w0 = img.shape[:2]
        s = self.imgsz
        scale = min(s / h0, s / w0)
        nh, nw = int(round(h0 * scale)), int(round(w0 * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((s, s, 3), 114, dtype=np.uint8)
        pad_x, pad_y = (s - nw) // 2, (s - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        blob = canvas[:, :, ::-1].astype(np.float32) / 255.0  # BGR->RGB
        blob = blob.transpose(2, 0, 1)[None]  # NCHW
        return np.ascontiguousarray(blob), scale, (pad_x, pad_y)

    # ---- NMS (纯 numpy) ----
    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = scores.argsort()[::-1]
        keep: List[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
            order = order[1:][iou <= iou_thr]
        return keep

    def detect(self, img: np.ndarray, conf: Optional[float] = None,
               classes: Optional[Sequence[int]] = None) -> List[Detection]:
        """单帧检测。返回按置信度降序的 Detection 列表 (原图坐标)。"""
        if cv2 is None or img is None:
            return []
        blob, scale, (pad_x, pad_y) = self._preprocess(img)
        out = self.sess.run(None, {self.input_name: blob})[0]  # [1, 4+nc, A]
        pred = out[0].T  # [A, 4+nc]
        boxes_cxcywh = pred[:, :4]
        cls_scores = pred[:, 4:]
        max_scores = cls_scores.max(axis=1)
        thr = conf if conf is not None else self.conf
        mask = max_scores >= thr
        if classes is not None:
            cls_mask = np.zeros_like(mask)
            for c in classes:
                if 0 <= c < cls_scores.shape[1]:
                    cls_mask |= (cls_scores.argmax(axis=1) == c) & mask
            mask = cls_mask
        if not mask.any():
            return []
        boxes_cxcywh = boxes_cxcywh[mask]
        cls_scores = cls_scores[mask]
        cls_ids = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(cls_ids)), cls_ids]

        x1 = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
        y1 = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
        x2 = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
        y2 = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2
        # 还原到原图坐标
        x1 = (x1 - pad_x) / scale
        x2 = (x2 - pad_x) / scale
        y1 = (y1 - pad_y) / scale
        y2 = (y2 - pad_y) / scale
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        result: List[Detection] = []
        for c in np.unique(cls_ids):
            cm = cls_ids == c
            keep = self._nms(boxes[cm], scores[cm], self.iou)
            idx = np.where(cm)[0][keep]
            for i in idx:
                result.append(Detection(
                    cls=int(c),
                    cls_name=self.class_names[c] if c < len(self.class_names) else str(c),
                    conf=float(scores[i]),
                    box=(float(boxes[i][0]), float(boxes[i][1]), float(boxes[i][2]), float(boxes[i][3])),
                ))
        result.sort(key=lambda d: d.conf, reverse=True)
        return result


HOOP_CLASS_NAMES = ["Basketball", "Basketball Hoop"]
BALL_RICH_CLASS_NAMES = [
    "ball-in-basket", "ball_vis_full", "ball_vis_partial", "ball_vis_visible",
    "number", "player", "player-in-possession", "player-jump-shot",
    "player-layup-dunk", "player-shot-block", "referee", "rim",
]

# rich 模型中"球"相关的类别 (验证进球用)
BALL_CLASSES = (0, 1, 2, 3)      # ball-in-basket / full / partial / visible
RIM_CLASS = 11
BALL_IN_BASKET_CLASS = 0


def find_model(models_dir: str, name: str) -> Optional[str]:
    """在候选目录里找模型文件, 找不到返回 None。"""
    candidates = [
        Path(models_dir) / name,
        Path(models_dir) / "models_onnx" / name,
        Path(models_dir).parent / "models_onnx" / name,
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def load_hoop_detector(models_dir: str, conf: float = 0.3) -> Optional[OnnxYolo]:
    p = find_model(models_dir, "hoop_yolo11n.onnx")
    if not p:
        return None
    try:
        # 640 输入: 实测对远景小筐检出率 0/40 -> 16/40 (720x324 手持视频)
        return OnnxYolo(p, HOOP_CLASS_NAMES, imgsz=640, conf=conf)
    except Exception:
        return None


def load_ball_detector(models_dir: str, conf: float = 0.3) -> Optional[OnnxYolo]:
    p = find_model(models_dir, "ball_rich_yolo11s.onnx")
    if not p:
        return None
    try:
        return OnnxYolo(p, BALL_RICH_CLASS_NAMES, imgsz=480, conf=conf)
    except Exception:
        return None
