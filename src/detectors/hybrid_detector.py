"""进球检测 v15 — 双模型混合检测器

使用两个模型：
1. YOLO11s basketball (boris-gans/basketball-yolo11s-detect) - 检测球员、球、跳投姿势、号码
2. basketball_shot.pt - 检测篮筐（rim）

核心逻辑：
- 当 player-jump-shot 出现时，启动候选
- 跟踪球位置变化 1-2 秒
- 如果球从下到上再到下穿过篮筐附近区域 → 进球
- 配合网动确认

20秒最小进球间隔
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
from collections import deque
import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class ShotEvent:
    frame_idx: int
    timestamp: float
    confidence: float


class HybridShotDetector:
    """v15: 双模型 + 球轨迹跟踪"""

    def __init__(self, primary_model_path: str, hoop_model_path: str, conf_threshold: float = 0.25):
        self.primary_model = YOLO(primary_model_path)
        self.hoop_model = YOLO(hoop_model_path)
        try:
            import torch
            if torch.cuda.is_available():
                self.primary_model.to('cuda:0')
                self.hoop_model.to('cuda:0')
        except Exception:
            pass
        self._persistent_hoop: Optional[Tuple[float, float, float, float]] = None
        self._hoop_miss_frames: int = 0
        self._max_hoop_miss: int = 300
        self._prev_net_gray: Optional[np.ndarray] = None
        self.conf_threshold = conf_threshold

    @staticmethod
    def _bbox_area(bbox: Tuple[float, float, float, float]) -> float:
        x1, y1, x2, y2 = bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def _detect_hoop(self, frame: np.ndarray) -> Optional[Tuple]:
        """使用 basketball_shot.pt 检测篮筐"""
        results = self.hoop_model(frame, verbose=False, conf=0.05, device='cuda:0')
        best_hoop = None
        best_score = -1.0
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_name = r.names[int(box.cls[0])].lower()
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                if "hoop" in cls_name or "rim" in cls_name:
                    area = self._bbox_area((x1, y1, x2, y2))
                    score = conf * (1 + area / 50000.0)
                    if score > best_score:
                        best_score = score
                        best_hoop = (x1, y1, x2, y2)

        if best_hoop is not None:
            self._persistent_hoop = best_hoop
            self._hoop_miss_frames = 0
        else:
            self._hoop_miss_frames += 1
            if self._hoop_miss_frames > self._max_hoop_miss:
                self._persistent_hoop = None

        return best_hoop if best_hoop is not None else self._persistent_hoop

    def _detect_primary(self, frame: np.ndarray) -> Tuple[List, List, List, List, List]:
        """使用 YOLO11s basketball 模型检测:
        Returns: (balls, players, jump_shots, layups, in_possession)
        Each item: (x1,y1,x2,y2,conf) or (x1,y1,x2,y2,conf, cx,cy) for ball
        """
        results = self.primary_model(frame, verbose=False, conf=0.15, device='cuda:0')
        balls = []
        players = []
        jump_shots = []
        layups = []
        in_possession = []

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_name = r.names[int(box.cls[0])]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                if 'ball_vis' in cls_name.lower() or cls_name == 'ball':
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    balls.append((cx, cy, conf, x1, y1, x2, y2))
                elif cls_name == 'player':
                    players.append((x1, y1, x2, y2, conf))
                elif cls_name == 'player-jump-shot':
                    jump_shots.append((x1, y1, x2, y2, conf))
                elif cls_name == 'player-layup-dunk':
                    layups.append((x1, y1, x2, y2, conf))
                elif cls_name == 'player-in-possession':
                    in_possession.append((x1, y1, x2, y2, conf))

        return balls, players, jump_shots, layups, in_possession

    def _net_motion(self, frame: np.ndarray, hoop: Tuple) -> float:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, hoop)
        hw, hh = x2 - x1, y2 - y1
        cx = (x1 + x2) // 2
        nx1, nx2 = max(0, cx - int(hw * 0.8)), min(w, cx + int(hw * 0.8))
        ny1, ny2 = max(0, y2 - int(hh * 0.3)), min(h, y2 + int(hh * 3.0))
        if nx2 <= nx1 or ny2 <= ny1:
            return 0.0
        region = frame[ny1:ny2, nx1:nx2]
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self._prev_net_gray is None or gray.shape != self._prev_net_gray.shape:
            self._prev_net_gray = gray
            return 0.0
        diff = cv2.absdiff(gray, self._prev_net_gray)
        energy = float(np.percentile(diff, 92)) / 255.0
        self._prev_net_gray = gray
        return energy

    def detect_video(self, video_path: str, fps: float,
                     sample_every: int = 1, max_frames: int = None,
                     progress_callback=None) -> List[ShotEvent]:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total = min(total, max_frames)

        events: List[ShotEvent] = []
        energy_hist = deque(maxlen=300)
        frame_idx = 0
        last_event_frame = -99999
        min_gap_frames = int(20.0 * fps)

        # 当前候选状态
        # 当 jump_shot 或 layup 出现时启动
        candidate_active = False
        candidate_start_frame = -99999
        candidate_window_frames = int(2.0 * fps)  # 2 秒窗口
        # 候选窗口内的球 y 位置历史
        candidate_ball_y: deque = deque(maxlen=30)
        candidate_max_y = 0  # 球上升到的最高点
        candidate_min_y = 99999  # 球下降到的最低点
        candidate_hoop_y_top = 0
        candidate_hoop_y_bottom = 0

        self._persistent_hoop = None
        self._hoop_miss_frames = 0
        self._prev_net_gray = None

        while frame_idx < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            # Detect hoop
            hoop = self._detect_hoop(frame)

            if hoop is None:
                self._prev_net_gray = None
                energy_hist.append(0.0)
                frame_idx += sample_every
                if frame_idx % 1000 == 0 and progress_callback:
                    progress_callback(frame_idx, total)
                continue

            hx1, hy1, hx2, hy2 = hoop
            hoop_cy = (hy1 + hy2) / 2
            hoop_h = hy2 - hy1

            # Compute net motion
            energy = self._net_motion(frame, hoop)
            energy_hist.append(energy)

            # Detect primary (ball, players, etc.)
            balls, players, jump_shots, layups, in_poss = self._detect_primary(frame)

            # 启动候选：jump_shot 或 layup（高置信度）
            # 过滤低置信度的 jump_shot（0.2-0.3 的几乎都是误报）
            high_conf_shot = any(j[4] >= 0.35 for j in jump_shots) or any(l[4] >= 0.35 for l in layups)
            if high_conf_shot and not candidate_active:
                candidate_active = True
                candidate_start_frame = frame_idx
                candidate_ball_y.clear()
                candidate_max_y = 0
                candidate_min_y = 99999
                candidate_hoop_y_top = hy1
                candidate_hoop_y_bottom = hy2
                # 记录跳投者位置，用于过滤相邻帧的同一次跳投
                self._last_shot_frame = frame_idx
            elif (jump_shots or layups) and not candidate_active and frame_idx - getattr(self, '_last_shot_frame', -99999) > int(2.0 * fps):
                # 较低的跳投信号，但距离上次跳投超过 2 秒
                candidate_active = True
                candidate_start_frame = frame_idx
                candidate_ball_y.clear()
                candidate_max_y = 0
                candidate_min_y = 99999
                self._last_shot_frame = frame_idx

            # 跟踪球位置
            if candidate_active and balls:
                # 选 y 最小的球（最高位置的）
                highest_ball = min(balls, key=lambda b: b[1])
                ball_y = highest_ball[1]
                candidate_ball_y.append(ball_y)
                candidate_max_y = max(candidate_max_y, ball_y)
                candidate_min_y = min(candidate_min_y, ball_y)

            # 检查候选窗口
            if candidate_active:
                window_elapsed = frame_idx - candidate_start_frame
                if window_elapsed >= candidate_window_frames:
                    # 窗口结束，判断是否为进球
                    # 信号：球在候选窗口内从低到高再到低（接近 hoop_y_bottom）
                    # 或者球在窗口中从低到高，然后到达 hoop 附近然后下降
                    is_made_shot = False
                    confidence = 0.5

                    if candidate_max_y > 0 and candidate_min_y < 99999:
                        # 球轨迹范围
                        trajectory_range = candidate_max_y - candidate_min_y
                        # 球的最低点应远低于篮筐顶部（球落地/穿过网）
                        # 球的最高点应接近或高于篮筐顶部
                        if (candidate_min_y > hy2 + 10 and
                            candidate_max_y < hy1 - 5 and
                            trajectory_range > hoop_h * 1.0):
                            # 球从下到上（不高于篮筐）然后又下来了？没意义
                            is_made_shot = False
                        elif (candidate_min_y > hy2 + 5 and
                              candidate_max_y >= hy1 - hoop_h * 0.3 and
                              trajectory_range > hoop_h * 0.5):
                            # 球从篮筐下方上升到篮筐附近
                            is_made_shot = True
                            confidence = 0.75
                        elif (trajectory_range > hoop_h * 0.5 and
                              len(candidate_ball_y) >= 3):
                            # 球有较大 y 变化，趋势是从高到低（穿网）
                            ys = list(candidate_ball_y)
                            # 检查后段球的 y 是否下降
                            tail = ys[-3:] if len(ys) >= 3 else ys
                            if all(tail[i] > tail[i+1] for i in range(len(tail)-1) if tail[i+1] < tail[i]):
                                # 球在持续下降
                                if min(tail) > hy2 - 5:
                                    is_made_shot = True
                                    confidence = 0.7
                            # 或者球在 hoop y 范围内出现过
                            ball_in_hoop_zone = any(hy1 - 10 <= y <= hy2 + 20 for y in ys)
                            if ball_in_hoop_zone and min(ys) > hy2:
                                is_made_shot = True
                                confidence = 0.7

                    # 网动确认
                    if is_made_shot and len(energy_hist) >= 5:
                        recent = list(energy_hist)[-min(len(energy_hist), 30):]
                        if len(recent) >= 3:
                            peak = max(recent)
                            baseline_vals = list(energy_hist)[:max(0, len(energy_hist) - len(recent))]
                            baseline_vals = baseline_vals[-60:] if len(baseline_vals) > 60 else baseline_vals
                            if len(baseline_vals) >= 5:
                                baseline = float(np.median(baseline_vals))
                                mad = float(np.median(np.abs(np.array(baseline_vals) - baseline)))
                                threshold = baseline + max(4.0 * mad, 0.04)
                                if peak > threshold and peak > 0.03:
                                    confidence = min(0.95, confidence + 0.1)
                                else:
                                    # 网动不够强，但 jump_shot 信号很强的话仍接受
                                    if confidence < 0.7:
                                        is_made_shot = False

                    if is_made_shot and frame_idx - last_event_frame > min_gap_frames:
                        events.append(ShotEvent(
                            frame_idx=frame_idx,
                            timestamp=frame_idx / fps if fps > 0 else 0,
                            confidence=confidence,
                        ))
                        last_event_frame = frame_idx

                    candidate_active = False
                    candidate_ball_y.clear()

            if frame_idx % 1000 == 0 and progress_callback:
                progress_callback(frame_idx, total)

            frame_idx += sample_every

        cap.release()
        return events


if __name__ == '__main__':
    import time
    detector = HybridShotDetector(
        primary_model_path='D:/linux/basketball-shot-clipper/models_hf/best.pt',
        hoop_model_path='D:/linux/basketball-shot-clipper/models/basketball_shot.pt',
    )
    cap = cv2.VideoCapture(r'D:\BOMBE篮球录像\20260613\clip_2-4min.mp4')
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    start = time.time()
    events = detector.detect_video(
        r'D:\BOMBE篮球录像\20260613\clip_2-4min.mp4',
        fps, sample_every=1,
    )
    elapsed = time.time() - start
    print(f'2min clip: Found {len(events)} shots in {elapsed:.1f}s')
    for e in events:
        print(f'  t={e.timestamp:.1f}s, conf={e.confidence:.2f}')
