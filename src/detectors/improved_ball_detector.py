"""进球检测 v20 — 多模型融合 + 静态误检过滤 + 穿筐轨迹 + 投篮动作触发

改进点：
1. 每帧只运行每个模型一次，提取所有类别
2. 用 basketball_shot.pt 检测 hoop + Basketball
3. 用 yolo11s_basketball.pt 检测 ball + player-jump-shot
4. 用 446f6e6e79/v1-yolo11m_finetuned.pt 额外检测 Ball
5. 预扫描建立静态误检黑名单
6. 严格穿筐轨迹：上方 -> 筐内 -> 下方 + 网动确认
7. 用 player-jump-shot 降低漏检
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
from collections import deque, defaultdict
import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class ShotEvent:
    frame_idx: int
    timestamp: float
    confidence: float
    method: str


class PositionHistogram:
    """统计检测位置出现频率，过滤静态误检（天花板灯、记分牌等）"""
    def __init__(self, bin_size: int = 15):
        self.bin_size = bin_size
        self.counts: Dict[Tuple[int, int], int] = defaultdict(int)
        self.total = 0
        self.blacklist: set = set()

    def add(self, cx: float, cy: float):
        key = (int(cx / self.bin_size), int(cy / self.bin_size))
        self.counts[key] += 1
        self.total += 1

    def build_blacklist(self, min_ratio: float = 0.25, min_count: int = 30):
        self.blacklist.clear()
        if self.total == 0:
            return
        for key, cnt in self.counts.items():
            ratio = cnt / self.total
            if ratio >= min_ratio and cnt >= min_count:
                self.blacklist.add(key)

    def is_blacklisted(self, cx: float, cy: float) -> bool:
        key = (int(cx / self.bin_size), int(cy / self.bin_size))
        return key in self.blacklist


class ImprovedBallDetector:
    def __init__(self, hoop_model_path: str, ball_model_path: str,
                 extra_ball_model_path: str = None,
                 confidence_threshold: float = 0.1):
        self.hoop_model = YOLO(hoop_model_path)
        self.ball_model = YOLO(ball_model_path)
        self.extra_ball_model = YOLO(extra_ball_model_path) if extra_ball_model_path else None

        try:
            import torch
            if torch.cuda.is_available():
                self.hoop_model.to('cuda:0')
                self.ball_model.to('cuda:0')
                if self.extra_ball_model:
                    self.extra_ball_model.to('cuda:0')
        except Exception:
            pass

        self.confidence_threshold = confidence_threshold

        # 静态误检统计
        self.hoop_hist = PositionHistogram(bin_size=20)
        self.ball_hist = PositionHistogram(bin_size=15)
        self.prescan_done = False

        # hoop 状态: (x1,y1,x2,y2,score,frames_seen)
        self._hoops: List[Tuple] = []
        self._hoop_miss_frames: int = 0
        self._max_hoop_miss: int = 45  # 120→45: hoop 消失后更快清空，避免在 hoop 已离开画面时误检
        # v14: 高置信度 hoop 检测 miss 计数 — conf > 0.20 才算"真正看到筐"
        # hoop_model conf=0.05 时会随机假检筐（球员身体等），导致 miss 计数被错误重置
        self._hoop_high_conf_miss: int = 0

        # 网动: 每个 hoop 一个能量历史
        self._prev_net_gray: Dict[int, Optional[np.ndarray]] = {}
        self._net_energy_hists: Dict[int, deque] = {}

        # 球轨迹: track_id -> deque of (frame_idx, x, y, conf)
        self._ball_tracks: Dict[int, deque] = {}
        self._next_track_id = 0

        # 投篮动作历史
        self._jump_shot_history: deque = deque(maxlen=60)  # (frame_idx, x, y, conf)
        self._sample_every: int = 1  # 由 detect_video 设置

    @staticmethod
    def _is_valid_hoop(bbox: Tuple, frame_h: int, frame_w: int) -> bool:
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        if w < 20 or h < 15:
            return False
        if w < h * 0.3 or w > h * 5:
            return False
        cy = (y1 + y2) / 2
        if cy > frame_h * 0.75 or cy < frame_h * 0.1:
            return False
        cx = (x1 + x2) / 2
        if cx < frame_w * 0.05 or cx > frame_w * 0.95:
            return False
        return True

    def _detect_frame(self, frame: np.ndarray, frame_h: int, frame_w: int,
                      force_extra_ball: bool = False):
        """每帧只运行各模型一次，返回 hoops, balls, jump_shots"""
        hoops = []
        balls = []
        jump_shots = []

        # 1. basketball_shot.pt -> hoop + Basketball
        results = self.hoop_model(frame, verbose=False, conf=0.05, device='cuda:0')
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_name = r.names[int(box.cls[0])].lower()
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

                if 'hoop' in cls_name or 'rim' in cls_name:
                    if self._is_valid_hoop((x1, y1, x2, y2), frame_h, frame_w):
                        if not self.prescan_done or not self.hoop_hist.is_blacklisted(cx, cy):
                            hoops.append((x1, y1, x2, y2, conf))
                elif cls_name == 'basketball':
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 5 or bh < 5 or bw > frame_w * 0.15 or bh > frame_h * 0.15:
                        continue
                    if not self.prescan_done or not self.ball_hist.is_blacklisted(cx, cy):
                        balls.append((cx, cy, conf * 1.0))

        # 2. yolo11s_basketball.pt -> ball classes + jump-shot
        results = self.ball_model(frame, verbose=False, conf=0.10, device='cuda:0')
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_name = r.names[int(box.cls[0])].lower()
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

                if 'ball' in cls_name:
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 4 or bh < 4 or bw > frame_w * 0.12 or bh > frame_h * 0.12:
                        continue
                    if not self.prescan_done or not self.ball_hist.is_blacklisted(cx, cy):
                        # ball-in-basket 是强信号
                        weight = 1.5 if 'in-basket' in cls_name else 1.2
                        balls.append((cx, cy, conf * weight))
                elif 'jump-shot' in cls_name or 'layup' in cls_name or 'dunk' in cls_name:
                    jump_shots.append((None, cx, cy, conf))

        # 3. 446f6e6e79.pt -> Ball（仅在需要时运行，节省算力）
        use_extra = force_extra_ball or bool(jump_shots)
        if not use_extra and self._hoops and balls:
            # 或当已有球在主 hoop 附近时
            main_hoop = self._hoops[0]
            hcx, hcy = (main_hoop[0] + main_hoop[2]) / 2, (main_hoop[1] + main_hoop[3]) / 2
            hw, hh = main_hoop[2] - main_hoop[0], main_hoop[3] - main_hoop[1]
            for b in balls:
                if abs(b[0] - hcx) < hw * 2.0 and abs(b[1] - hcy) < hh * 3.0:
                    use_extra = True
                    break

        if use_extra and self.extra_ball_model:
            results = self.extra_ball_model(frame, verbose=False, conf=0.25, device='cuda:0')
            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    cls_name = r.names[int(box.cls[0])].lower()
                    if cls_name != 'ball':
                        continue
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 4 or bh < 4 or bw > frame_w * 0.12 or bh > frame_h * 0.12:
                        continue
                    if not self.prescan_done or not self.ball_hist.is_blacklisted(cx, cy):
                        balls.append((cx, cy, conf * 1.0))

        # 对球做简单聚类去重：相近位置只保留最高分
        balls = self._merge_nearby_balls(balls)

        return hoops, balls, jump_shots

    @staticmethod
    def _merge_nearby_balls(balls: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        """合并距离小于 25px 的球检测，保留最高置信度"""
        if not balls:
            return []
        balls = sorted(balls, key=lambda b: -b[2])
        merged = []
        for b in balls:
            cx, cy, conf = b
            close = False
            for m in merged:
                mx, my, _ = m
                if (cx - mx) ** 2 + (cy - my) ** 2 < 625:  # 25px
                    close = True
                    break
            if not close:
                merged.append(b)
        return merged

    def _update_hoops(self, hoops: List[Tuple], frame_w: int, frame_h: int):
        if hoops:
            self._hoop_miss_frames = 0
            # v14b: 只有 conf > 0.12 的检测才算"真正看到筐"
            # hoop_model conf=0.05 会在球员身体等处随机假检，不应重置 high_conf_miss
            # 0.20 太严格会过滤远距离筐的真实进球; 0.12 平衡误检过滤与真实进球保留
            if any(h[4] > 0.12 for h in hoops):
                self._hoop_high_conf_miss = 0
            else:
                self._hoop_high_conf_miss += 1
            used = set()
            new_hoops = []
            for hoop in hoops:
                x1, y1, x2, y2, conf = hoop
                matched = False
                for i, (hx1, hy1, hx2, hy2, hscore, hframes) in enumerate(self._hoops):
                    if i in used:
                        continue
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    hcx, hcy = (hx1 + hx2) / 2, (hy1 + hy2) / 2
                    if abs(cx - hcx) < frame_w * 0.08 and abs(cy - hcy) < frame_h * 0.08:
                        new_x1 = hx1 * 0.7 + x1 * 0.3
                        new_y1 = hy1 * 0.7 + y1 * 0.3
                        new_x2 = hx2 * 0.7 + x2 * 0.3
                        new_y2 = hy2 * 0.7 + y2 * 0.3
                        new_score = max(conf, hscore * 0.95)
                        new_hoops.append((new_x1, new_y1, new_x2, new_y2, new_score, hframes + 1))
                        used.add(i)
                        matched = True
                        break
                if not matched:
                    new_hoops.append((x1, y1, x2, y2, conf, 1))
            for i, h in enumerate(self._hoops):
                if i not in used and h[5] > 5:
                    new_hoops.append((h[0], h[1], h[2], h[3], h[4] * 0.95, h[5]))
            # 按面积 × 置信度排序，只保留最大的篮筐（= 最近的篮筐）
            new_hoops.sort(key=lambda x: (x[2]-x[0]) * (x[3]-x[1]) * x[4], reverse=True)
            self._hoops = new_hoops[:1]  # 只追踪最近的篮筐
        else:
            self._hoop_miss_frames += 1
            self._hoop_high_conf_miss += 1
            if self._hoop_miss_frames > self._max_hoop_miss:
                self._hoops = []
            else:
                self._hoops = [(h[0], h[1], h[2], h[3], h[4] * 0.98, h[5]) for h in self._hoops]

    def _update_ball_tracks(self, balls: List[Tuple[float, float, float]], frame_idx: int):
        to_remove = []
        for tid, q in self._ball_tracks.items():
            while q and frame_idx - q[0][0] > 60:
                q.popleft()
            if not q:
                to_remove.append(tid)
        for tid in to_remove:
            del self._ball_tracks[tid]

        if not balls:
            return

        matched_balls = set()
        track_ids = list(self._ball_tracks.keys())

        for tid in track_ids:
            last = self._ball_tracks[tid][-1]
            lx, ly = last[1], last[2]
            best_i = None
            best_d = 999999
            for i, b in enumerate(balls):
                if i in matched_balls:
                    continue
                cx, cy, _ = b
                d = (cx - lx) ** 2 + (cy - ly) ** 2
                if d < best_d and d < 22500:  # 150px
                    best_d = d
                    best_i = i
            if best_i is not None:
                cx, cy, conf = balls[best_i]
                self._ball_tracks[tid].append((frame_idx, cx, cy, conf))
                matched_balls.add(best_i)

        for i, b in enumerate(balls):
            if i in matched_balls:
                continue
            cx, cy, conf = b
            self._ball_tracks[self._next_track_id] = deque(maxlen=90)
            self._ball_tracks[self._next_track_id].append((frame_idx, cx, cy, conf))
            self._next_track_id += 1

    def _net_motion(self, frame: np.ndarray, hoop_idx: int, hoop: Tuple) -> float:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, hoop[:4])
        hw, hh = x2 - x1, y2 - y1
        cx = (x1 + x2) // 2
        # 网动区域：集中在篮网本身，减少球员手臂/身体干扰
        nx1, nx2 = max(0, cx - int(hw * 0.7)), min(w, cx + int(hw * 0.7))
        ny1, ny2 = max(0, y2), min(h, y2 + int(hh * 2.5))
        if nx2 <= nx1 or ny2 <= ny1:
            return 0.0
        region = frame[ny1:ny2, nx1:nx2]
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        prev = self._prev_net_gray.get(hoop_idx)
        if prev is None or gray.shape != prev.shape:
            self._prev_net_gray[hoop_idx] = gray
            return 0.0
        diff = cv2.absdiff(gray, prev)
        energy = float(np.percentile(diff, 90)) / 255.0
        self._prev_net_gray[hoop_idx] = gray
        return energy

    def _net_motion_peak(self, hoop_idx: int, min_recent_frames: int = 10) -> Tuple[bool, float]:
        """检查指定 hoop 最近网动是否出现显著峰值"""
        hist = self._net_energy_hists.get(hoop_idx)
        if hist is None or len(hist) < min_recent_frames + 10:
            return False, 0.0
        recent = list(hist)[-min_recent_frames:]
        baseline_vals = list(hist)[:-min_recent_frames]
        if len(baseline_vals) < 10:
            return False, 0.0
        peak = max(recent)
        baseline = float(np.median(baseline_vals[-60:]))
        mad = float(np.median(np.abs(np.array(baseline_vals[-60:]) - baseline)))
        threshold = baseline + max(4.0 * mad, 0.05)
        return peak > threshold and peak > 0.05, peak

    def _check_shot_made(self, frame_idx: int, fps: float) -> Optional[ShotEvent]:
        """严格穿筐轨迹检测，检查所有 hoop"""
        if not self._hoops:
            return None

        # hoop 必须最近实际检测到（避免 hoop 已离开画面时误检）
        # ball_through_hoop 方法本身已很严格（需完整穿筐轨迹），放宽到 2 秒
        if self._hoop_miss_frames > int(2.0 * fps / 2):  # 2 秒内需检测到
            return None

        # 遍历每个 track
        for tid, q in self._ball_tracks.items():
            if len(q) < 4:
                continue
            frames = [x[0] for x in q]
            xs = [x[1] for x in q]
            ys = [x[2] for x in q]
            confs = [x[3] for x in q]

            # 对每个 hoop 检查
            for hoop in self._hoops:
                hx1, hy1, hx2, hy2 = hoop[:4]
                hcx = (hx1 + hx2) / 2
                hw = hx2 - hx1
                hh = hy2 - hy1

                # 找连续下降段
                for start in range(len(ys) - 3):
                    # 找到从上方进入筐的候选起点
                    if ys[start] > hy1 - hh * 0.3 or abs(xs[start] - hcx) > hw * 0.8:
                        continue

                    # 向后找：连续 3 帧以上 y 单调增，且 x 保持在筐宽 0.8 以内，穿过筐
                    enter_idx = None
                    through_idx = None
                    exit_idx = None
                    prev_y = ys[start]
                    consecutive = 1
                    for i in range(start + 1, len(ys)):
                        if ys[i] >= prev_y and abs(xs[i] - hcx) <= hw * 0.6:
                            consecutive += 1
                            prev_y = ys[i]
                            if enter_idx is None and ys[i] < hy1:
                                enter_idx = i
                            if through_idx is None and hy1 <= ys[i] <= hy2:
                                through_idx = i
                            if ys[i] > hy2:
                                exit_idx = i
                                break
                        else:
                            break

                    if enter_idx is None or through_idx is None or exit_idx is None:
                        continue
                    if consecutive < 3:
                        continue

                    # 穿过筐的垂直位移
                    y_drop = ys[exit_idx] - ys[enter_idx]
                    if y_drop < max(20, hh * 0.4):
                        continue

                    # 时间跨度
                    dt = (frames[exit_idx] - frames[enter_idx]) / fps
                    if dt < 0.05 or dt > 0.8:
                        continue

                    # 网动确认（使用对应 hoop）
                    hoop_idx = self._hoops.index(hoop)
                    motion_ok, peak = self._net_motion_peak(hoop_idx, min_recent_frames=10)

                    # ball-in-basket 强信号: 穿筐段多数帧置信度都高才认（降低误检）
                    through_confs = confs[enter_idx:exit_idx+1]
                    strong_ball = len(through_confs) >= 2 and sum(1 for c in through_confs if c > 0.6) >= max(2, len(through_confs)//2)

                    # 必须网动确认；仅在穿筐段置信度极高时才单独放行
                    if motion_ok or strong_ball:
                        conf = float(np.mean(confs[enter_idx:exit_idx+1]))
                        # 网动 + 穿筐双重确认给高分，仅强球给中分
                        bonus = 0.25 if (motion_ok and strong_ball) else (0.15 if motion_ok else 0.05)
                        return ShotEvent(
                            frame_idx=frames[exit_idx],
                            timestamp=frames[exit_idx] / fps,
                            confidence=min(0.99, conf + bonus),
                            method='ball_through_hoop'
                        )

        return None

    def _check_jump_shot_made(self, frame_idx: int, fps: float) -> Optional[ShotEvent]:
        """检测到投篮动作后，检查后续 2 秒内是否有球穿过筐"""
        if not self._hoops or not self._jump_shot_history:
            return None

        # 最近是否有投篮动作（0.3-2.0 秒前）
        recent_jump = None
        for js in reversed(self._jump_shot_history):
            dt_frames = frame_idx - js[0]
            if int(0.3 * fps) <= dt_frames <= int(2.0 * fps):
                recent_jump = js
                break
        if recent_jump is None:
            return None

        # 检查最近 2 秒球轨迹，对所有 hoop
        window_frames = int(2.0 * fps)
        ball_through = False
        exit_frame = frame_idx
        exit_conf = 0.0
        for tid, q in self._ball_tracks.items():
            recent_points = [(f, x, y, c) for f, x, y, c in q if frame_idx - f <= window_frames]
            if len(recent_points) < 3:
                continue
            for hoop in self._hoops:
                hx1, hy1, hx2, hy2 = hoop[:4]
                hcx = (hx1 + hx2) / 2
                hw = hx2 - hx1
                above = None
                below = None
                for f, x, y, c in recent_points:
                    if y < hy1 and abs(x - hcx) < hw * 0.7:
                        above = (f, x, y, c)
                    if y > hy2 and abs(x - hcx) < hw * 0.7:
                        below = (f, x, y, c)
                        break
                if above is not None and below is not None:
                    ball_through = True
                    exit_frame = below[0]
                    exit_conf = below[3]
                    break
            if ball_through:
                break

        # 投篮动作 + 网动峰值 -> 进球（收紧: 网动峰值需更强）
        if ball_through:
            for hoop_idx, hoop in enumerate(self._hoops):
                motion_ok, peak = self._net_motion_peak(hoop_idx, min_recent_frames=15)
                if motion_ok and peak > 0.20:  # 额外要求峰值强度
                    return ShotEvent(
                        frame_idx=exit_frame,
                        timestamp=exit_frame / fps,
                        confidence=min(0.90, exit_conf + 0.15),  # 降低虚高置信度
                        method='jump_shot_ball_through'
                    )
        return None

    def _check_net_motion_peak_shot(self, frame_idx: int, fps: float) -> Optional[ShotEvent]:
        """当某个 hoop 的网动出现强峰值且附近有球（必须），判为进球

        收紧:
        - hoop 必须最近实际检测到（hoop_miss_frames 小），不仅是追踪记忆
        - 必须同时有球在筐平面附近 + 网动峰值显著高于基线
        - 球与峰值帧必须在 1 秒内（时间一致）
        """
        if not self._hoops:
            return None

        # hoop 必须最近实际检测到（而非仅追踪记忆），否则可能是 hoop 已离开画面
        if self._hoop_miss_frames > int(0.5 * fps / 2):  # 0.5 秒内需检测到
            return None

        # v14: 要求最近 0.7 秒内有较高置信度 (conf > 0.12) 的 hoop 检测
        # hoop_model conf=0.05 会随机假检筐（球员身体等），低 conf 检测不应算"筐可见"
        # 真实进球时筐应较清晰可见 (conf > 0.12); 球员遮挡时只有 conf < 0.10 假检
        # v14b: 0.20→0.12, 0.5s→0.7s (更宽松，避免过滤远距离筐的真实进球)
        if self._hoop_high_conf_miss > int(0.7 * fps / 2):
            if 26000 <= frame_idx <= 26600:
                print(f"  [DEBUG v14] f={frame_idx} t={frame_idx/fps:.1f}s BLOCKED by high_conf_miss={self._hoop_high_conf_miss} miss={self._hoop_miss_frames}", flush=True)
            return None

        for hoop_idx, hoop in enumerate(self._hoops):
            hist = self._net_energy_hists.get(hoop_idx)
            if hist is None or len(hist) < 20:
                continue

            # 检查最近窗口内是否有峰值
            window_size = int(1.0 * fps / 2) + 1  # ~1s
            recent = list(hist)[-window_size:]
            if len(recent) < 3:
                continue
            peak = max(recent)
            if peak < 0.45:
                continue

            # 基线
            baseline_vals = list(hist)[:-window_size]
            if len(baseline_vals) < 10:
                continue
            baseline = float(np.median(baseline_vals[-60:]))
            mad = float(np.median(np.abs(np.array(baseline_vals[-60:]) - baseline)))
            threshold = baseline + max(5.0 * mad, 0.08)
            if peak < threshold:
                continue

            # v11: 要求峰值后能量显著下降 — 区分真实进球与持续运动
            # 真实进球: 球穿过筐 → 网动短暂峰值后迅速衰减
            # 误检: 球员走过/摄像机移动 → 网动持续高位，峰值在窗口末尾或不下降
            peak_idx = recent.index(peak)
            if peak_idx == len(recent) - 1:
                continue  # 峰值在窗口末尾 — 运动仍在持续，等待后续帧确认衰减
            after_peak = recent[peak_idx + 1:]
            if not any(e < peak * 0.5 for e in after_peak):
                continue  # 峰值后能量未降至一半以下 — 持续运动，非短暂进球事件

            # v13: 限制峰值持续时间 — 真实进球是短暂事件（球穿过筐 1-2 帧）
            # 如果能量持续高位（多个样本 > peak*0.5），说明是持续运动（球员走过等），非进球
            # 实测: 真实进球 1-4 个样本高于峰值一半; 误检（球员走过网区域）9 个样本持续高位
            samples_above_half = sum(1 for e in recent if e > peak * 0.5)
            if samples_above_half > 5:
                if 26000 <= frame_idx <= 26600:
                    print(f"  [DEBUG v14] f={frame_idx} t={frame_idx/fps:.1f}s BLOCKED by v13: samples_above_half={samples_above_half} peak={peak:.3f}", flush=True)
                continue  # 持续高位 > 5 样本 (~0.33s) = 持续运动，非短暂进球

            if 26000 <= frame_idx <= 26600:
                print(f"  [DEBUG v14] f={frame_idx} t={frame_idx/fps:.1f}s PASSED energy checks: peak={peak:.3f} samples_above_half={samples_above_half} high_conf_miss={self._hoop_high_conf_miss}", flush=True)

            hx1, hy1, hx2, hy2 = hoop[:4]
            hcx, hcy = (hx1 + hx2) / 2, (hy1 + hy2) / 2
            hw, hh = hx2 - hx1, hy2 - hy1

            # 定位峰值帧（需乘 sample_every: 每个历史条目代表 sample_every 帧的间隔）
            peak_offset = recent.index(peak)
            sample_every = getattr(self, '_sample_every', 1)
            peak_frame = frame_idx - (len(recent) - 1 - peak_offset) * sample_every

            # 必须: 球在筐平面或下方，且与峰值帧时间一致（1 秒内）
            # v10: 收紧球位置条件 — 球必须在筐平面 (y >= hy1) 或下方
            #   原条件 hy1 - hh*0.3 允许球在筐上方，导致 hoop_model 随机假检
            #   (conf=0.05 时偶发误检篮球) 被当作进球确认。真实进球球必穿过筐，
            #   所以至少有一帧球在筐平面或下方。
            ball_near = False
            ball_conf = 0.0
            best_ball_frame = peak_frame
            best_dist = float('inf')
            for tid, q in self._ball_tracks.items():
                for f, x, y, c in reversed(q):
                    if frame_idx - f > fps:
                        break
                    # 球与峰值帧必须在 1 秒内
                    if abs(f - peak_frame) > fps:
                        continue
                    # 球需在筐的垂直范围内：y >= hy1（筐平面或下方），排除筐上方假检
                    if abs(x - hcx) < hw * 0.9 and hy1 <= y <= hy2 + hh * 1.0:
                        ball_near = True
                        ball_conf = max(ball_conf, c)
                        hoop_mid = (hy1 + hy2) / 2
                        dist = abs(y - hoop_mid)
                        if dist < best_dist:
                            best_dist = dist
                            best_ball_frame = f
                if ball_near:
                    break

            if not ball_near:
                continue  # 没有球在筐平面/下方或时间不一致，不判进球

            # 时间戳用峰值帧（更接近真实进球时刻）
            return ShotEvent(
                frame_idx=peak_frame,
                timestamp=peak_frame / fps,
                confidence=min(0.92, 0.65 + ball_conf * 0.2 + min(0.1, peak * 0.1)),
                method='net_motion_peak'
            )

        return None

    def detect_video(self, video_path: str, fps: float,
                     sample_every: int = 2, max_frames: int = None,
                     progress_callback=None) -> List[ShotEvent]:
        self._sample_every = sample_every  # 保存供 peak_frame 计算使用
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total = min(total, max_frames)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        events: List[ShotEvent] = []
        frame_idx = 0
        last_event_frame = -99999
        min_gap_frames = int(3.0 * fps)

        # 预扫描阶段
        prescan_total = min(total, int(20 * fps))
        print(f'Prescanning first {prescan_total} frames (step={sample_every*3})...')
        prescan_idx = 0
        while prescan_idx < prescan_total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, prescan_idx)
            ret, frame = cap.read()
            if not ret:
                break
            hoops, balls, _ = self._detect_frame(frame, frame_h, frame_w)
            for h in hoops:
                cx, cy = (h[0] + h[2]) / 2, (h[1] + h[3]) / 2
                self.hoop_hist.add(cx, cy)
            for b in balls:
                self.ball_hist.add(b[0], b[1])
            prescan_idx += sample_every * 3

        self.hoop_hist.build_blacklist(min_ratio=0.25, min_count=30)
        self.ball_hist.build_blacklist(min_ratio=0.25, min_count=40)
        self.prescan_done = True
        print(f'Blacklist built: hoops={len(self.hoop_hist.blacklist)}, balls={len(self.ball_hist.blacklist)}')

        cap.release()
        cap = cv2.VideoCapture(video_path)

        while frame_idx < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            hoops, balls, jump_shots = self._detect_frame(frame, frame_h, frame_w)

            self._update_hoops(hoops, frame_w, frame_h)
            self._update_ball_tracks(balls, frame_idx)

            for js in jump_shots:
                # js 是 (None, cx, cy, conf)，需要补上 frame_idx
                self._jump_shot_history.append((frame_idx, js[1], js[2], js[3]))

            if self._hoops:
                for hoop_idx, hoop in enumerate(self._hoops):
                    if hoop_idx not in self._net_energy_hists:
                        self._net_energy_hists[hoop_idx] = deque(maxlen=300)
                    energy = self._net_motion(frame, hoop_idx, hoop)
                    self._net_energy_hists[hoop_idx].append(energy)

            if frame_idx - last_event_frame > min_gap_frames:
                event = self._check_shot_made(frame_idx, fps)
                if event is None:
                    event = self._check_jump_shot_made(frame_idx, fps)
                if event is None:
                    event = self._check_net_motion_peak_shot(frame_idx, fps)

                if event is not None and event.frame_idx - last_event_frame > min_gap_frames:
                    events.append(event)
                    last_event_frame = event.frame_idx
                    self._ball_tracks.clear()

            if frame_idx % 2000 == 0 and progress_callback:
                progress_callback(frame_idx, total)

            frame_idx += sample_every

        cap.release()

        # 后处理：过近的 detection 只保留置信度最高的
        events = self._merge_close_events(events, fps)

        return events

    def _merge_close_events(self, events: List[ShotEvent], fps: float,
                            min_gap_seconds: float = 8.0) -> List[ShotEvent]:
        """合并时间过近的检测，优先保留高置信度"""
        if not events:
            return events
        # 按时间排序
        events = sorted(events, key=lambda e: e.frame_idx)
        merged = [events[0]]
        for e in events[1:]:
            last = merged[-1]
            if e.frame_idx - last.frame_idx < min_gap_seconds * fps:
                # 保留置信度更高的
                if e.confidence > last.confidence:
                    merged[-1] = e
            else:
                merged.append(e)
        return merged


if __name__ == '__main__':
    import time
    detector = ImprovedBallDetector(
        hoop_model_path='models/basketball_shot.pt',
        ball_model_path='models/yolo11s_basketball.pt',
        extra_ball_model_path='models_hf/446f6e6e79/v1-yolo11m_finetuned.pt',
    )
    video = r'D:\BOMBE篮球录像\20260613\2917c1306ca60dd7bd308509fef4b9ba.mp4'
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    start = time.time()
    events = detector.detect_video(video, fps, sample_every=2)
    print(f'Found {len(events)} shots in {time.time() - start:.1f}s')
    for e in events:
        print(f'  t={e.timestamp:.1f}s conf={e.confidence:.2f} method={e.method}')
