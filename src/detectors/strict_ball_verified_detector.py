"""进球检测 v19 — 球轨迹上升后下降 + 网动

最简而有效的检测：
1. 旧模型检测 hoop
2. 旧模型+新模型检测球
3. 当球 y 位置出现明显上升（y 减少 >= 50px）然后再下降（y 增加 >= 30px）
4. 球必须出现在 hoop 附近
5. 网动确认

30 秒最小间隔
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


class StrictBallVerifiedDetector:
    """v19: 球轨迹上升后下降"""

    def __init__(self, model_path: str, confidence_threshold: float = 0.25,
                 ball_model_path: str = None):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.ball_model = None
        # Default to bundled yolo11s basketball model
        if ball_model_path is None:
            import os
            default_ball_path = os.path.join(os.path.dirname(model_path), 'yolo11s_basketball.pt')
            if os.path.exists(default_ball_path):
                ball_model_path = default_ball_path
        if ball_model_path:
            try:
                self.ball_model = YOLO(ball_model_path)
            except Exception:
                pass
        try:
            import torch
            if torch.cuda.is_available():
                self.model.to('cuda:0')
                if self.ball_model:
                    self.ball_model.to('cuda:0')
        except Exception:
            pass
        self._persistent_hoop: Optional[Tuple[float, float, float, float]] = None
        self._hoop_miss_frames: int = 0
        self._max_hoop_miss: int = 200
        self._prev_net_gray: Optional[np.ndarray] = None

    @staticmethod
    def _bbox_area(bbox: Tuple[float, float, float, float]) -> float:
        x1, y1, x2, y2 = bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @staticmethod
    def _is_valid_hoop(hoop: Tuple[float, float, float, float], frame_h: int, frame_w: int) -> bool:
        x1, y1, x2, y2 = hoop
        w = x2 - x1
        h = y2 - y1
        if w < 30 or h < 20:
            return False
        if w < h * 0.4 or w > h * 3.5:
            return False
        cy = (y1 + y2) / 2
        if cy > frame_h * 0.65:
            return False
        if cy < frame_h * 0.05:
            return False
        cx = (x1 + x2) / 2
        if cx < frame_w * 0.1 or cx > frame_w * 0.9:
            return False
        return True

    def _detect(self, frame: np.ndarray) -> Tuple[Optional[Tuple], List[Tuple]]:
        h, w = frame.shape[:2]
        results = self.model(frame, verbose=False, conf=0.05, device='cuda:0')
        best_hoop = None
        best_hoop_score = -1.0
        balls = []

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_name = r.names[int(box.cls[0])].lower()
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

                if "hoop" in cls_name or "rim" in cls_name:
                    area = self._bbox_area((x1, y1, x2, y2))
                    score = conf * (1 + area / 50000.0)
                    if score > best_hoop_score:
                        if self._is_valid_hoop((x1, y1, x2, y2), h, w):
                            best_hoop_score = score
                            best_hoop = (x1, y1, x2, y2)
                elif "basketball" in cls_name and conf >= 0.05:
                    balls.append((cx, cy, conf))

        if best_hoop is not None:
            self._persistent_hoop = best_hoop
            self._hoop_miss_frames = 0
        else:
            self._hoop_miss_frames += 1
            if self._hoop_miss_frames > self._max_hoop_miss:
                self._persistent_hoop = None

        active_hoop = best_hoop if best_hoop is not None else self._persistent_hoop

        # Use new model for additional ball detection
        if self.ball_model:
            try:
                results2 = self.ball_model(frame, verbose=False, conf=0.20, device='cuda:0')
                for r in results2:
                    if r.boxes is None:
                        continue
                    for box in r.boxes:
                        cls_name = r.names[int(box.cls[0])].lower()
                        if 'ball' in cls_name and 'basketball' not in cls_name:
                            conf = float(box.conf[0])
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                            balls.append((cx, cy, conf))
            except Exception:
                pass

        return active_hoop, balls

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
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        events: List[ShotEvent] = []
        energy_hist = deque(maxlen=300)
        frame_idx = 0
        last_event_frame = -99999
        min_gap_frames = int(30.0 * fps)

        # 球 y 位置历史: deque of (frame_idx, ball_y, ball_conf)
        # 限制为最近 30 帧（约 1 秒）
        ball_y_history: deque = deque(maxlen=30)
        # 球 x 位置历史（同一时间）
        ball_x_history: deque = deque(maxlen=30)
        # 常驻误检过滤
        persistent_pos: Dict[Tuple[int, int], int] = {}

        self._persistent_hoop = None
        self._hoop_miss_frames = 0
        self._prev_net_gray = None

        while frame_idx < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            hoop, balls = self._detect(frame)

            if hoop is None:
                self._prev_net_gray = None
                energy_hist.append(0.0)
                ball_y_history.clear()
                frame_idx += sample_every
                if frame_idx % 2000 == 0 and progress_callback:
                    progress_callback(frame_idx, total)
                continue

            hx1, hy1, hx2, hy2 = hoop
            hcx, hcy = (hx1 + hx2) / 2, (hy1 + hy2) / 2
            hoop_h = hy2 - hy1
            hoop_w = hx2 - hx1

            # 找 hoop 区域内的球
            in_zone_balls = []
            for b in balls:
                bx, by, bc = b
                if abs(bx - hcx) > hoop_w * 1.5:
                    continue
                if by < hy1 - hoop_h * 1.5 or by > hy2 + hoop_h * 3.0:
                    continue
                # 常驻误检
                pos_key = (int(bx) // 6, int(by) // 6)
                persistent_pos[pos_key] = persistent_pos.get(pos_key, 0) + 1
                if persistent_pos[pos_key] > 4:
                    continue
                in_zone_balls.append((bx, by, bc))

            current_ball_y = None
            current_ball_x = None
            current_ball_conf = 0
            if in_zone_balls:
                in_zone_balls.sort(key=lambda b: abs(b[1] - hcy))
                bx, by, bc = in_zone_balls[0]
                current_ball_y = by
                current_ball_x = bx
                current_ball_conf = bc

            ball_y_history.append((frame_idx, current_ball_y, current_ball_conf))
            ball_x_history.append((frame_idx, current_ball_x))

            energy = self._net_motion(frame, hoop)
            energy_hist.append(energy)

            # 检测进球：球 y 在最近 20 帧内先降后升（上升后下降）
            if current_ball_y is not None and frame_idx - last_event_frame > min_gap_frames:
                ys = [(fi, by, bc) for fi, by, bc in ball_y_history if by is not None]
                if len(ys) >= 5:
                    # 球 y 值序列
                    y_values = [by for _, by, _ in ys]
                    min_y = min(y_values)
                    max_y = max(y_values)
                    min_idx = y_values.index(min_y)
                    max_idx = y_values.index(max_y)

                    # 上升后下降的模式
                    if min_idx < max_idx:  # 先到最低点（最高位置）后到最高点（最低位置）
                        # 计算上升和下降幅度
                        up_amount = max_y - y_values[min_idx]  # negative (y went up)
                        # 球必须先升后降
                        if min_idx > 0 and max_idx < len(ys) - 1:
                            # 检查上升（前面 y 逐渐减小到 min_y）
                            pre_ys = y_values[:min_idx+1]
                            # 检查下降（min_y 之后 y 逐渐增大）
                            post_ys = y_values[min_idx:]

                            # 上升幅度（y 减少）
                            up_diff = pre_ys[0] - pre_ys[-1] if pre_ys else 0
                            # 下降幅度（y 增加）
                            down_diff = post_ys[-1] - post_ys[0] if post_ys else 0

                            # 球必须确实上升 >= 30px 然后下降 >= 20px
                            if up_diff >= 30 and down_diff >= 20:
                                # 网动确认
                                motion_ok = False
                                if len(energy_hist) >= 5:
                                    recent = list(energy_hist)[-min(len(energy_hist), 40):]
                                    if len(recent) >= 3:
                                        peak = max(recent)
                                        baseline_vals = list(energy_hist)[:max(0, len(energy_hist) - len(recent))]
                                        baseline_vals = baseline_vals[-60:] if len(baseline_vals) > 60 else baseline_vals
                                        if len(baseline_vals) >= 5:
                                            baseline = float(np.median(baseline_vals))
                                            mad = float(np.median(np.abs(np.array(baseline_vals) - baseline)))
                                            threshold = baseline + max(4.0 * mad, 0.04)
                                            if peak > threshold and peak > 0.04:
                                                motion_ok = True
                                else:
                                    motion_ok = True

                                if motion_ok:
                                    # 球穿过 hoop 的位置就是 shot
                                    # shot 时间 = max_y 时刻 (球到达最低点 = 最高位置 = 出手后到达最高点)
                                    # 实际：球穿过 hoop 在 min_y 和 max_y 之间
                                    # 用 max_y 的 frame_idx 作为 shot time
                                    peak_frame = ys[max_idx][0]
                                    events.append(ShotEvent(
                                        frame_idx=peak_frame,
                                        timestamp=peak_frame / fps if fps > 0 else 0,
                                        confidence=0.85,
                                    ))
                                    last_event_frame = frame_idx
                                    ball_y_history.clear()
                                    ball_x_history.clear()
                                    persistent_pos.clear()

            if frame_idx % 2000 == 0 and progress_callback:
                progress_callback(frame_idx, total)

            frame_idx += sample_every

        cap.release()
        return events


if __name__ == '__main__':
    import time
    detector = StrictBallVerifiedDetector(
        'models/basketball_shot.pt',
        confidence_threshold=0.25,
        ball_model_path='D:/linux/basketball-shot-clipper/models_hf/best.pt',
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
    print(f'Found {len(events)} shots in {elapsed:.1f}s')
    for e in events:
        print(f'  t={e.timestamp:.1f}s, conf={e.confidence:.2f}')
