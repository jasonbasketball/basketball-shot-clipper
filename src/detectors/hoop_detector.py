"""自动识别最近篮筐位置

启发式 (固定机位, 近筐在画面上半部):
1. 多帧采样, 累积 Sobel 边缘能量图, 找能量最高的 50x50 区域 (= 篮板/筐附近)
2. 在该区域下方 (偏移 +20..+90) 找静态白像素 = 篮网
3. 输出 ROI

准确率有限, 不同场地差异大; 失败请用 per_video 手动标定.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


WINDOW = 50
SEARCH_STEP = 4
STATIC_THR = 0.3
UPPER_Y = 320


def _accumulate_edges(video_path: str, n_samples: int = 4):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return None
    h = w = None
    edge_acc = None
    cnt = 0
    for i in range(n_samples):
        fi = int(total * (i + 1) / (n_samples + 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        if h is None:
            h, w = frame.shape[:2]
            edge_acc = np.zeros((h, w), dtype=np.float32)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        np.add(edge_acc, mag, out=edge_acc)
        cnt += 1
    cap.release()
    if cnt == 0 or edge_acc is None:
        return None
    edge_acc /= cnt
    edge_acc[UPPER_Y:, :] = 0
    return edge_acc


def _accumulate_static_white(video_path: str, n_samples: int = 4):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return None
    h = w = None
    white_acc = None
    cnt = 0
    for i in range(n_samples):
        fi = int(total * (i + 1) / (n_samples + 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        if h is None:
            h, w = frame.shape[:2]
            white_acc = np.zeros((h, w), dtype=np.float32)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        np.add(white_acc, (gray > 150), out=white_acc)
        cnt += 1
    cap.release()
    if cnt == 0 or white_acc is None:
        return None
    return white_acc / cnt


def _find_strongest_region(edge_acc: np.ndarray) -> Optional[Tuple[int, int]]:
    h, w = edge_acc.shape
    best_val = 0.0
    best = None
    for y in range(0, max(1, h - WINDOW), SEARCH_STEP):
        for x in range(0, max(1, w - WINDOW), SEARCH_STEP):
            v = edge_acc[y:y + WINDOW, x:x + WINDOW].sum()
            if v > best_val:
                best_val = v
                best = (x, y)
    return best


def _find_net_below(white_acc: np.ndarray, region: Tuple[int, int]) -> Optional[Tuple[int, int, int, int]]:
    x0, y0 = region
    h, w = white_acc.shape
    rx1 = max(0, x0 - 40)
    rx2 = min(w, x0 + WINDOW + 40)
    ry1 = min(h, y0 + 20)
    ry2 = min(h, y0 + 90)
    if ry1 >= ry2:
        return None
    sub = white_acc[ry1:ry2, rx1:rx2]
    static = (sub >= STATIC_THR).astype(np.uint8) * 255
    if static.max() == 0:
        return None
    n, _, stats, _ = cv2.connectedComponentsWithStats(static, connectivity=8)
    best, best_area = None, 0
    for i in range(1, n):
        x1, y1, bw, bh, area = stats[i]
        if area < 30 or bh < 6:
            continue
        ar = bw / max(bh, 1)
        if ar < 0.25 or ar > 2.5:
            continue
        if area > best_area:
            best_area = area
            best = (x1 + rx1, y1 + ry1, x1 + bw + rx1, y1 + bh + ry1)
    return best


def detect_segments(video_path: str) -> Optional[List[Tuple[Optional[float], Tuple[int, int, int, int]]]]:
    edge_acc = _accumulate_edges(video_path, n_samples=4)
    if edge_acc is None:
        return None

    region = _find_strongest_region(edge_acc)
    if region is None:
        return None

    white_acc = _accumulate_static_white(video_path, n_samples=4)
    net_roi = _find_net_below(white_acc, region) if white_acc is not None else None

    if net_roi is None:
        net_roi = (region[0] + 5, region[1] + 25, region[0] + WINDOW - 5, region[1] + 70)

    return [(None, (int(net_roi[0]), int(net_roi[1]), int(net_roi[2]), int(net_roi[3])))]