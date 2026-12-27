"""进球检测 v2 — 自适应检测器 (adaptive)

目标: 在 v1 (net_ripple) 基础上同时解决两个痛点:
1. 误报 — 引入 ONNX 球模型二次验证: 真进球窗口内必须看到球向筐/入筐,
   纯人手蹭网、无球扰动被剔除。
2. 动态机位视频无法剪辑 — 相机自运动检测 + 篮筐跟踪 + 运动补偿帧差:
   手持/移动镜头下网 ROI 随筐移动, 扣除全局平移后再算网动能量。

固定机位路径与 v1 完全一致 (候选生成直接复用 NetRippleDetector,
不改变任何已调优阈值), 只在候选之上叠加球验证 -> 零回归风险。

不依赖 torch: ONNX 模型 + onnxruntime; 模型缺失时自动跳过球验证
(行为退化为 v1), 不影响可用性。
"""
from __future__ import annotations

import logging
from bisect import bisect_left
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("basketball_clipper")

try:
    from .onnx_yolo import (
        BALL_CLASSES,
        BALL_IN_BASKET_CLASS,
        load_ball_detector,
        load_hoop_detector,
    )
    _ONNX_AVAILABLE = True
except Exception:  # pragma: no cover - onnxruntime 缺失
    _ONNX_AVAILABLE = False

from .net_ripple_detector import (
    DIFF_THR,
    ENERGY_OVERRIDE,
    NetRippleDetector,
    ShotEvent as RippleShotEvent,
)


@dataclass
class ShotEvent:
    frame_idx: int
    timestamp: float
    confidence: float
    method: str = "adaptive"
    detail: dict | None = None


# ---- 动态机位常数 ----
REF_NET_H = 34.0          # 参考网高 (lqsp 标定网 34px), 用于阈值缩放
TRAVEL_MIN = 25.0
DOWN_MIN = 12.0
RATIO_MIN = 0.5
MIN_GAP = 2.0
BALL_WINDOW_BEFORE = 1.3
BALL_WINDOW_AFTER = 0.5
# 篮筐跟踪: 检测命中后用 ORB 全局运动传播的最长时间; 超过则视为"丢失",
# 该时段不做网动检测 (避免用错 ROI 产生误报)。
HOOP_PREDICT_MAX_SEC = 2.0
# 动态机位球证据兜底: 轨迹判别在小 ROI 上噪声大, 球在筐边/下落是更强的进球信号。
# 能量 >= 该值的峰才做球验证; 球证据 >= BALL_OVERRIDE_SCORE 可越过轨迹判别。
BALL_OVERRIDE_MIN_ENERGY = 10.0
BALL_OVERRIDE_SCORE = 0.72          # ball_near_net / ball_descend 及以上
# 同一个进球的网晃动/球在筐边会连续产生多个能量峰与球证据峰:
# 时间间隔 <= 该值的事件合并为一个 (保留置信度更高的那个)。
DYNAMIC_EVENT_MERGE_SEC = 4.0

# 灵敏度预设 — 默认优先召回 (低分辨率下球常小到检测不到, no_ball ≠ 非进球)
#   ball_mode: "gate"=按规则剔除, "score"=仅调整置信度, "off"=关闭
#   gate_ball_floor: 球证据得分低于此值才可能被剔除 (0.15 = 仅"完全无球")
#   gate_energy_keep: 能量达到此值的事件一律保留 (强网动 = 扣篮/挂框/打板, 球可能看不到)
SENSITIVITY_PRESETS = {
    "strict":    {"ball_mode": "gate", "gate_ball_floor": 0.45, "gate_energy_keep": ENERGY_OVERRIDE, "peak_k": 7.0},
    "balanced":  {"ball_mode": "gate", "gate_ball_floor": 0.15, "gate_energy_keep": 13.0, "peak_k": 6.0},
    "sensitive": {"ball_mode": "score", "gate_ball_floor": 0.0, "gate_energy_keep": 0.0, "peak_k": 5.0},
}

MOTION_STATIC_P50 = 1.2     # 相邻抽样帧平移中位数 < 1.2px -> 固定机位
MOTION_DYNAMIC_FRAC = 0.10  # >3px 帧对占比超过 10% -> 动态机位
                            # 实测: 三个已知固定视频 frac=0.000; 真实手持视频 0.17


def classify_camera_motion(video_path: str, sample_fps: float = 4.0,
                           max_checks: int = 400,
                           progress_callback=None) -> Tuple[str, float, float]:
    """快速判断相机是否运动 (相位相关, 抽样帧对)。

    返回 (mode, p50_px, frac_big): mode ∈ {"static", "dynamic"}。
    供检测器与标定预检共用: 动态机位无需标定网 ROI (检测器自动跟踪篮筐)。
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(fps / max(0.5, sample_fps)))
    shifts: List[float] = []
    prev_small = None
    idx = 0
    n_checked = 0
    while idx < total and n_checked < max_checks:
        if idx and not all(cap.grab() for _ in range(step-1)):
            break
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.cvtColor(cv2.resize(frame, (480, 272)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_small is not None:
            shift, _resp = cv2.phaseCorrelate(prev_small, small)
            mag = float(np.hypot(shift[0] * 2.0, shift[1] * 2.0))
            shifts.append(mag)
            n_checked += 1
            if progress_callback and n_checked % 50 == 0:
                progress_callback(n_checked, max_checks)
        prev_small = small
        idx += step
    cap.release()
    if not shifts:
        return "static", 0.0, 0.0
    arr = np.array(shifts)
    p50 = float(np.median(arr))
    frac_big = float((arr > 3.0).mean())
    mode = "static" if (p50 < MOTION_STATIC_P50 and frac_big < MOTION_DYNAMIC_FRAC) else "dynamic"
    return mode, p50, frac_big


def _portion(callback, start, span):
    """把独立阶段的完成数映射至千分制的检测进度。"""
    def notify(current, total):
        if callback:
            callback(round(start + span * current / max(1, total)), 1000)
    return notify


class AdaptiveDetector:
    """自适应进球检测器。

    segments 语义与 net_ripple 相同: [(until_seconds|None, net_roi(x1,y1,x2,y2))]。
    固定机位时直接用这些 ROI (与 v1 一致); 动态机位时用篮筐跟踪取代静态 ROI。
    """

    def __init__(self, segments: Optional[List] = None, models_dir: str = ".",
                 sensitivity: str = "balanced", broadcast: bool = True):
        self.broadcast = broadcast
        self.segments_input = [(u, tuple(int(v) for v in roi)) for u, roi in (segments or [])]
        self.models_dir = models_dir
        preset = SENSITIVITY_PRESETS.get(sensitivity, SENSITIVITY_PRESETS["balanced"])
        self.ball_mode = preset["ball_mode"]
        self.gate_ball_floor = preset["gate_ball_floor"]
        self.gate_energy_keep = preset["gate_energy_keep"]
        self.peak_k = preset["peak_k"]
        self.sensitivity = sensitivity
        self.camera_mode = "static"
        self._hoop_model = None
        self._ball_model = None
        self._models_loaded = False
        # 兼容 pipeline 的 segments 属性
        self.segments = [{"until": u, "net": r} for u, r in self.segments_input]

    # ================= 模型懒加载 =================
    def _ensure_models(self):
        if self._models_loaded or not _ONNX_AVAILABLE:
            return
        try:
            # 筐模型用低阈值: 跟踪靠中值滤波+插值去噪, 宁可多检保证轨迹连续
            self._hoop_model = load_hoop_detector(self.models_dir, conf=0.15)
        except Exception as e:
            logger.warning("hoop ONNX load failed: %s", e)
        try:
            # 球模型用低阈值: 544p 画面里球很小, 宁可多检不能漏检 (漏球=漏进球)
            self._ball_model = load_ball_detector(self.models_dir, conf=0.22)
        except Exception as e:
            logger.warning("ball ONNX load failed: %s", e)
        self._models_loaded = True
        logger.info("ONNX models: hoop=%s ball=%s",
                    "ok" if self._hoop_model else "missing",
                    "ok" if self._ball_model else "missing")

    # ================= 相机运动分类 =================
    def _classify_camera(self, video_path: str, fps: float, total_frames: int,
                         progress_callback=None) -> str:
        mode, p50, frac_big = classify_camera_motion(
            video_path, progress_callback=progress_callback)
        logger.info("camera motion: p50=%.2fpx frac>3px=%.2f -> %s", p50, frac_big, mode)
        return mode

    # ================= 球验证 =================
    def _verify_ball(self, video_path: str, fps: float, peak_frame: int,
                     roi_at) -> Tuple[float, str]:
        """窗口内找球。返回 (得分0~1, 证据)。模型缺失 -> (0.5, 'no_model')。"""
        self._ensure_models()
        if self._ball_model is None:
            return 0.5, "no_model"
        f0 = max(0, int(peak_frame - BALL_WINDOW_BEFORE * fps))
        f1 = int(peak_frame + BALL_WINDOW_AFTER * fps)
        step = max(1, int(fps / 15))
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        ball_pts: List[Tuple[int, float, float]] = []
        relative = []  # 移动机位使用相对于篮筐的位置，排除摇镜和画面远端的传球
        in_basket = 0
        for fi in range(f0, f1 + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if (fi - f0) % step != 0:
                continue
            dets = self._ball_model.detect(frame)
            for d in dets:
                if self.camera_mode == "dynamic" and d.cls in BALL_CLASSES:
                    net = roi_at(fi / fps)
                    if net is None:
                        continue
                    x1, y1, x2, y2 = net
                    dx = ((d.box[0] + d.box[2]) - (x1+x2)) / (2*max(8, x2-x1))
                    dy = ((d.box[1] + d.box[3])/2 - y1) / max(8, y2-y1)
                    if abs(dx) > 1.8 or not -2.8 <= dy <= 2:
                        continue
                    relative.append((fi, dx, dy))
                if d.cls == BALL_IN_BASKET_CLASS:
                    in_basket += 1
                elif d.cls in BALL_CLASSES:
                    cx = (d.box[0] + d.box[2]) / 2
                    cy = (d.box[1] + d.box[3]) / 2
                    ball_pts.append((fi, cx, cy))
        cap.release()

        if in_basket >= 1:
            return 1.0, f"ball_in_basket×{in_basket}"
        if self.camera_mode == "dynamic":
            near = [(f, y) for f, x, y in relative if abs(x) <= .85 and -.9 <= y <= 1.25]
            if any(0 < f2-f <= .55*fps and y < .1 and y2 > .15 and y2-y > .35
                   for f, y in near for f2, y2 in near):
                return .9, f"ball_descend(near={len(near)})"
            if len({f for f, _ in near}) >= 2:
                return .72, f"ball_near_net(near={len(near)})"
            return (.5, "ball_sparse") if relative else (.1, "no_ball")
        if len(ball_pts) >= 3:
            ys = [p[2] for p in ball_pts]
            k = max(1, len(ys) // 3)
            early, late = float(np.mean(ys[:k])), float(np.mean(ys[-k:]))
            near_net = 0
            for fi, cx, cy in ball_pts:
                net = roi_at(fi / fps)
                if net is None:
                    continue
                x1, y1, x2, y2 = net
                if x1 - 90 <= cx <= x2 + 90 and y1 - 110 <= cy <= y2 + 100:
                    near_net += 1
            if late > early + 5 and near_net >= 2:
                return 0.9, f"ball_descend(n={len(ball_pts)},near={near_net})"
            if near_net >= 2:
                return 0.72, f"ball_near_net(n={len(ball_pts)},near={near_net})"
            return 0.4, f"ball_far(n={len(ball_pts)},near={near_net})"
        if len(ball_pts) >= 1:
            return 0.5, f"ball_sparse(n={len(ball_pts)})"
        return 0.1, "no_ball"

    # ================= 固定机位路径 =================
    def _detect_static(self, video_path: str, fps: float,
                       progress_callback=None) -> List[ShotEvent]:
        """v1 候选生成 + 球验证过滤。"""
        # segments 可能由 pipeline 在构造后通过 .segments 注入 (含 until/net)
        seg_tuples = [(s.get("until"), tuple(int(v) for v in s["net"]))
                      for s in self.segments if s.get("net")]
        if not seg_tuples:
            seg_tuples = self.segments_input
        ripple = NetRippleDetector(seg_tuples)
        base_events: List[RippleShotEvent] = ripple.detect_video(
            video_path, fps, progress_callback=_portion(progress_callback, 0, 620))

        def roi_at(t: float):
            seg = ripple._segment_for(t)
            return seg["net"]

        events: List[ShotEvent] = []
        n_rejected = 0
        report = _portion(progress_callback, 620, 380)
        for index, e in enumerate(base_events):
            report(index, len(base_events))
            ball_score, ball_ev = 0.5, "skip"
            if self.ball_mode != "off":
                ball_score, ball_ev = self._verify_ball(video_path, fps, e.frame_idx, roi_at)
            # 优先召回: 高能量事件(扣篮/挂框/打板)一律保留 —— 这类进球球常看不到;
            # 只有"能量弱 + 窗口内完全无球"才剔除 (ball_far/sparse 都算看到了球)
            energy = float((e.detail or {}).get("energy", 0.0))
            keep = self._gate_keep(self.ball_mode, ball_score, energy,
                                   self.gate_ball_floor, self.gate_energy_keep)
            if not keep:
                n_rejected += 1
                logger.info("ball-gate reject @%.1fs conf=%.3f ev=%s",
                            e.timestamp, e.confidence, ball_ev)
                continue
            conf = e.confidence
            if ball_ev != "skip":
                conf = max(0.3, min(0.99, conf + (ball_score - 0.5) * 0.10))
            merged_detail = dict(e.detail or {})
            merged_detail.update({"ball": ball_ev, "base_conf": round(e.confidence, 3)})
            events.append(ShotEvent(
                frame_idx=e.frame_idx, timestamp=e.timestamp, confidence=conf,
                method="adaptive", detail=merged_detail,
            ))
        logger.info("static: %d base events -> %d after ball gate (%d rejected)",
                    len(base_events), len(events), n_rejected)
        return events

    # ================= 动态机位: 篮筐跟踪 =================
    def _track_hoop(self, video_path: str, fps: float, total_frames: int,
                    progress_callback=None) -> List[Tuple[float, Tuple[int, int, int, int]]]:
        """每 0.5s 检测一次篮筐 -> [(t, 筐框)]。

        检测命中直接采用; 命中后的短时间空档 (<= HOOP_PREDICT_MAX_SEC) 用 ORB
        全局运动 (相似变换) 传播位置; 长时间没有检测则不猜位置 (该时段不参与
        检测, 避免用错 ROI 产生误报)。
        """
        self._ensure_models()
        if self._hoop_model is None:
            return []
        cap = cv2.VideoCapture(video_path)
        step = max(1, int(fps * 0.5))
        orb = cv2.ORB_create(1200)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        raw: List[Tuple[float, Optional[tuple], Optional[np.ndarray]]] = []
        prev_kp = prev_desc = None
        det_count = 0
        idx = 0
        while idx < total_frames:
            if idx and not all(cap.grab() for _ in range(step-1)):
                break
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            dets = self._hoop_model.detect(frame, classes=(1,))
            box = tuple(float(v) for v in dets[0].box) if dets else None
            if box is not None:
                det_count += 1
            # 相邻抽样帧 (0.5s 间隔) 的全局运动, 用于空档期间的篮筐位置传播
            motion = None
            kp, desc = orb.detectAndCompute(gray, None)
            if (prev_kp is not None and desc is not None and prev_desc is not None
                    and len(kp) > 10 and len(prev_kp) > 10):
                matches = bf.match(prev_desc, desc)
                if len(matches) >= 8:
                    matches = sorted(matches, key=lambda m: m.distance)[:150]
                    pa = np.float32([prev_kp[m.queryIdx].pt for m in matches])
                    pb = np.float32([kp[m.trainIdx].pt for m in matches])
                    M, mask = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                                          ransacReprojThreshold=3)
                    if M is not None and mask is not None and int(mask.sum()) >= 6:
                        motion = M
            raw.append((idx / fps, box, motion))
            prev_kp, prev_desc = kp, desc
            idx += step
            if progress_callback and idx % (step * 40) == 0:
                progress_callback(idx, total_frames)
        cap.release()

        if det_count < 5:
            logger.info("hoop detection insufficient: %d detections", det_count)
            return []

        track: List[Tuple[float, Tuple[int, int, int, int]]] = []
        last_box: Optional[list] = None
        last_det_t: Optional[float] = None
        for t, box, motion in raw:
            if box is not None:
                last_box = list(box)
                last_det_t = t
                track.append((t, tuple(int(round(v)) for v in box)))
            elif last_box is not None and last_det_t is not None \
                    and (t - last_det_t) <= HOOP_PREDICT_MAX_SEC:
                if motion is not None:
                    last_box = self._transform_box(last_box, motion)
                track.append((t, tuple(int(round(v)) for v in last_box)))
            else:
                last_box = None
        logger.info("hoop track: %d samples (%d detections)", len(track), det_count)
        return track

    @staticmethod
    def _transform_box(box, M: np.ndarray) -> list:
        """用 2x3 仿射矩阵 (ORB 全局运动) 变换框。"""
        x1, y1, x2, y2 = box
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        tr = pts @ M[:, :2].T + M[:, 2]
        return [float(tr[:, 0].min()), float(tr[:, 1].min()),
                float(tr[:, 0].max()), float(tr[:, 1].max())]

    @staticmethod
    def _net_from_hoop(hoop_box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """筐框 -> 网 ROI (框下部为网, 向下再延一段接住穿网球)。"""
        x1, y1, x2, y2 = hoop_box
        w, h = x2 - x1, y2 - y1
        return (int(x1 + w * 0.12), int(y1 + h * 0.30),
                int(x2 - w * 0.12), int(y2 + h * 0.22))

    @staticmethod
    def _gate_keep(ball_mode: str, ball_score: float, energy: float,
                   ball_floor: float, energy_keep: float) -> bool:
        """球验证门控决策 (静态/动态路径共用)。优先召回原则:

        - 非 "gate" 模式 (score/off): 一律保留 (只调置信度或不过滤)。
        - 能量 >= energy_keep: 保留 (扣篮/挂框/打板这类强网动, 球常常看不到)。
        - 球证据得分 >= ball_floor: 保留 (只要瞥见球就算数, 哪怕在画面边缘)。
        - 其余 (能量弱 + 完全无球): 剔除。
        """
        if ball_mode != "gate":
            return True
        if energy >= energy_keep:
            return True
        return ball_score >= ball_floor

    def _hoop_track_roi(self, track, t: float) -> Optional[Tuple[int, int, int, int]]:
        """t 时刻的网 ROI; 该时刻无可靠篮筐位置 (超出范围/空档过大) -> None。"""
        if not track:
            return None
        if t < track[0][0] - 1e-6 or t > track[-1][0] + 1e-6:
            return None
        if t <= track[0][0]:
            box = track[0][1]
        elif t >= track[-1][0]:
            box = track[-1][1]
        else:
            i = bisect_left(track, (t,))
            if track[i][0] == t:
                return self._net_from_hoop(track[i][1])
            t0, b0 = track[i - 1]
            t1, b1 = track[i]
            if t1 - t0 > 1.0:
                return None  # 轨迹空档过大 (长时间没检测到篮筐), 不猜位置
            a = (t - t0) / max(1e-6, t1 - t0)
            box = tuple(int(b0[k] + (b1[k] - b0[k]) * a) for k in range(4))
        return self._net_from_hoop(box)

    # ================= 动态机位: 能量扫描 + 轨迹 =================
    def _scan_energy_dynamic(self, video_path: str, fps: float, total_frames: int,
                             track, progress_callback=None) -> np.ndarray:
        """相位相关估计全局平移, 扣除相机自运动后在随动网 ROI 内做帧差。"""
        energy = np.zeros(total_frames, dtype=np.float32)
        cap = cv2.VideoCapture(video_path)
        small_size = (480, 272)
        prev_small = None
        prev_full = None
        idx = 0
        while idx < total_frames:
            ok, frame = cap.read()
            if not ok:
                break
            net = self._hoop_track_roi(track, idx / fps)
            full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(full, small_size).astype(np.float32)
            if net is not None and prev_small is not None and prev_full is not None:
                shift, _r = cv2.phaseCorrelate(prev_small, small)
                dx = int(round(shift[0] * (full.shape[1] / small_size[0])))
                dy = int(round(shift[1] * (full.shape[0] / small_size[1])))
                x1, y1, x2, y2 = net
                H, W = full.shape
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(W, x2), min(H, y2)
                px1, py1 = cx1 - dx, cy1 - dy
                px2, py2 = px1 + (cx2 - cx1), py1 + (cy2 - cy1)
                if 0 <= px1 and 0 <= py1 and px2 <= W and py2 <= H and cx2 > cx1 and cy2 > cy1:
                    g = full[cy1:cy2, cx1:cx2]
                    pg = prev_full[py1:py2, px1:px2]
                    if g.shape == pg.shape and g.size > 0:
                        energy[idx] = float(np.mean(np.abs(g.astype(np.int16) - pg.astype(np.int16))))
            prev_small = small
            prev_full = full
            idx += 1
            if progress_callback and idx % 1500 == 0:
                progress_callback(idx, total_frames)
        cap.release()
        return energy[:idx]

    def _travel_and_down_dynamic(self, video_path: str, fps: float, peak_frame: int,
                                 track) -> Tuple[float, float, float]:
        f0 = max(0, int(peak_frame - 1.0 * fps))
        f1 = int(peak_frame + 0.6 * fps)
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        frames = []
        for fi in range(f0, f1 + 1):
            ok, frame = cap.read()
            if not ok:
                break
            net = self._hoop_track_roi(track, fi / fps)
            if net is None:
                frames.append(None)
                continue
            x1, y1, x2, y2 = net
            H, W = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 - x1 < 8 or y2 - y1 < 8:
                frames.append(None)
                continue
            frames.append(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY))
        cap.release()

        rows: List[float] = []
        areas: List[float] = []
        prev = None
        for g in frames:
            if g is None:
                prev = None
                continue
            if prev is not None and g.shape == prev.shape:
                d = np.abs(g.astype(np.int16) - prev.astype(np.int16)).astype(np.uint8)
                mask = (d > DIFF_THR).astype(np.uint8)
                area = int(mask.sum())
                if area >= 8:
                    ys, _ = np.nonzero(mask)
                    rows.append(float(ys.mean()))
                    areas.append(area / float(mask.size))
            prev = g
        travel, down = NetRippleDetector._rows_to_feats(rows, fps)
        med_area = float(np.median(areas)) if areas else 1.0
        return travel, down, med_area

    def _detect_dynamic(self, video_path: str, fps: float, total_frames: int,
                        progress_callback=None) -> List[ShotEvent]:
        self._cb(progress_callback, "篮筐定位", 0, 1)
        track = self._track_hoop(video_path, fps, total_frames, _portion(progress_callback, 0, 400))
        self._cb(progress_callback, "篮筐定位", 1, 1)
        if not track:
            logger.warning("动态机位篮筐跟踪失败: 请确保画面中篮筐可见")
            return []

        self._cb(progress_callback, "进球检测", 0, total_frames)
        energy = self._scan_energy_dynamic(video_path, fps, total_frames, track, _portion(progress_callback, 400, 250))
        self._cb(progress_callback, "进球检测", total_frames, total_frames)

        if len(energy) == 0:
            return []
        med = float(np.median(energy))
        mad = float(np.median(np.abs(energy - med))) + 1e-6
        thr = max(med + self.peak_k * mad, 1.2)
        above = energy > thr
        peaks: List[Tuple[int, float]] = []
        i, n = 0, len(energy)
        while i < n:
            if above[i]:
                j = i
                while j < n and above[j]:
                    j += 1
                best = i + int(np.argmax(energy[i:j]))
                peaks.append((best, float(energy[best])))
                i = j
            else:
                i += 1
        merged: List[Tuple[int, float]] = []
        for fi, e in peaks:
            if merged and (fi - merged[-1][0]) / fps < MIN_GAP:
                if e > merged[-1][1]:
                    merged[-1] = (fi, e)
            else:
                merged.append((fi, e))
        logger.info("dynamic: %d candidate peaks (thr=%.2f)", len(merged), thr)

        def roi_at(t: float):
            return self._hoop_track_roi(track, t)

        events: List[ShotEvent] = []
        report = _portion(progress_callback, 650, 350)
        for index, (fi, e) in enumerate(merged):
            report(index, len(merged))
            t = fi / fps
            net = roi_at(t)
            if net is None:
                continue
            net_h = max(8, net[3] - net[1])
            scale = max(0.4, min(2.5, net_h / REF_NET_H))
            travel, down, med_area = self._travel_and_down_dynamic(video_path, fps, fi, track)
            ratio = (down / travel) if travel > 0 else 0.0
            traj_ok = (travel >= TRAVEL_MIN * scale and down >= DOWN_MIN * scale
                       and (ratio >= RATIO_MIN or e >= ENERGY_OVERRIDE))
            if med_area > 0.62 and e < ENERGY_OVERRIDE:
                continue  # 大面积扰动 = 人体蹭网

            # 球验证: 轨迹通过的候选必做; 轨迹不通过但能量够强的峰也用球证据兜底 ——
            # 动态小篮筐 ROI (15x22px) 上轨迹测量噪声大, 真实进球可能只因轨迹不达标
            # 被漏掉; 球在筐边/下落 (ball_score >= 0.72) 是更强的进球信号。
            ball_score, ball_ev = 0.5, "skip"
            if self.ball_mode != "off" and (traj_ok or e >= BALL_OVERRIDE_MIN_ENERGY):
                ball_score, ball_ev = self._verify_ball(video_path, fps, fi, roi_at)
            if self.sensitivity == "strict" and self._ball_model is not None and ball_score < .9:
                continue
            if not traj_ok:
                if self.ball_mode == "off":
                    continue
                if e < BALL_OVERRIDE_MIN_ENERGY or ball_score < BALL_OVERRIDE_SCORE:
                    continue
            # 优先召回: 高能量保留; 仅"能量弱 + 完全无球"才剔除 (与静态路径同一门控)
            if not self._gate_keep(self.ball_mode, ball_score, e,
                                   self.gate_ball_floor, self.gate_energy_keep):
                logger.info("dynamic ball-gate reject @%.1fs ev=%s", t, ball_ev)
                continue
            conf = 0.55 + min(0.25, e / 60.0) + min(0.1, ratio * 0.12)
            conf += (ball_score - 0.5) * 0.15
            conf = max(0.3, min(0.99, conf))
            events.append(ShotEvent(
                frame_idx=fi, timestamp=t, confidence=conf, method="adaptive",
                detail={"energy": round(e, 2), "travel": round(travel, 1),
                        "down": round(down, 1), "ratio": round(ratio, 2),
                        "area": round(med_area, 2), "ball": ball_ev,
                        "traj_ok": traj_ok},
            ))
        logger.info("dynamic: %d events after verification", len(events))
        # 同一进球的多个相邻峰合并 (保留置信度更高者)
        deduped = self._merge_nearby_events(events, DYNAMIC_EVENT_MERGE_SEC)
        logger.info("dynamic: %d events after merge", len(deduped))
        return deduped

    @staticmethod
    def _merge_nearby_events(events: List[ShotEvent], gap_sec: float) -> List[ShotEvent]:
        """时间间隔 <= gap_sec 的事件合并为一个 (保留置信度更高的)。"""
        ordered = sorted(events, key=lambda ev: ev.timestamp)
        merged: List[ShotEvent] = []
        for ev in ordered:
            if merged and ev.timestamp - merged[-1].timestamp <= gap_sec:
                if ev.confidence > merged[-1].confidence:
                    merged[-1] = ev
            else:
                merged.append(ev)
        return merged

    # ================= 主入口 =================
    def detect_video(self, video_path: str, fps: float, sample_every: int = 1,
                     progress_callback=None, max_frames: Optional[int] = None) -> List[ShotEvent]:
        cap = cv2.VideoCapture(video_path)
        real_fps = cap.get(cv2.CAP_PROP_FPS) or fps or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if max_frames:
            total = min(total, int(max_frames))

        self._cb(progress_callback, "相机分析", 0, 1)
        self.camera_mode = self._classify_camera(video_path, real_fps, total)
        self._cb(progress_callback, "相机分析", 1, 1)

        if self.camera_mode == "static" or not _ONNX_AVAILABLE:
            if self.camera_mode != "static":
                logger.warning("dynamic camera but ONNX unavailable -> falling back to static path")
            return self._detect_static(video_path, real_fps, progress_callback)
        if self.broadcast:
            from .broadcast import find_updates, locate_plays
            updates = find_updates(video_path, real_fps, total, _portion(progress_callback, 0, 250))
            if updates:
                self._ensure_models()
                if self._hoop_model is not None:
                    plays = locate_plays(video_path, real_fps, updates, self._hoop_model,
                                         self.sensitivity, _portion(progress_callback, 250, 750))
                    if plays:
                        logger.info("直播比分变化 %s 次，找到 %s 个回合", len(updates), len(plays))
                        return [ShotEvent(
                            frame_idx=fi, timestamp=fi / real_fps,
                            confidence=min(.96, .69 + score/210) if score else .61,
                            detail={"ball": "score_rim" if score else "score_review",
                                    "score_update": round(mark / real_fps, 2),
                                    "rim_motion": round(score, 2)},
                        ) for fi, mark, score in plays]
        return self._detect_dynamic(video_path, real_fps, total, progress_callback)

    @staticmethod
    def _cb(callback, phase, current, total):
        if callback:
            try:
                callback(phase, current, total)
            except Exception:
                pass
