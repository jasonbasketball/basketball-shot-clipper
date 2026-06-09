"""进球检测 v8 — 最近篮筐 + 轨迹跟踪穿框判定

策略:
1. 仅锁定视频中最近(面积最大且时序连续)的一个篮筐。
2. 仅在该篮筐附近寻找球。
3. 跟踪同一个球的连续轨迹，满足 "上方 -> 篮筐区域 -> 下方" 才记为进球。
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class ShotEvent:
    frame_idx: int
    timestamp: float
    confidence: float


@dataclass
class BallTrack:
    track_id: int
    last_frame: int
    last_x: float
    last_y: float
    observations: List[Tuple[int, float, float, str, float]]
    last_scored_frame: int = -9999


class YoloBallDetector:
    """YOLO 极低阈值球检测 v8"""

    def __init__(self, model_path: str, device: str = '', half: bool = True):
        self.model = YOLO(model_path)
        self.device = device or self._auto_device()
        try:
            self.model.to(self.device)
        except Exception:
            self.device = 'cpu'
        if self.device.startswith('cuda') and half:
            try:
                self.model.fuse()
                self.model.model.half()
            except Exception:
                pass
        self.half_enabled = bool(half) and self.device.startswith('cuda')
        self._target_hoop: Optional[Tuple[float, float, float, float]] = None

    @staticmethod
    def _auto_device() -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return 'cuda:0'
        except Exception:
            return 'cpu'
        return 'cpu'

    def _infer(self, frame):
        return self.model(
            frame,
            conf=0.01,
            verbose=False,
            device=self.device,
            half=self.half_enabled,
        )

    def detect_video(self, video_path: str, fps: float,
                     sample_every: int = 2, max_frames: int = None,
                     progress_callback=None) -> List[ShotEvent]:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total = min(total, max_frames)

        # Sequential read instead of `cap.set(POS_FRAMES, i)` per step.
        # Random seeking dominates the wall time for H.264 videos on WSL.
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        events: List[ShotEvent] = []
        frame_idx = 0
        last_event_frame = -9999
        min_gap = int(5.0 * fps) if fps > 0 else 150
        history_gap_frames = int(1.5 * fps) if fps > 0 else 45
        max_track_stale_frames = max(sample_every * 4, int(2.0 * fps)) if fps > 0 else 60

        active_tracks: Dict[int, BallTrack] = {}
        next_track_id = 1

        while frame_idx < total:
            if sample_every == 1:
                ret, frame = cap.read()
            else:
                for _ in range(sample_every):
                    ret = cap.grab()
                    if not ret:
                        break
                if ret:
                    ret, frame = cap.retrieve()
                else:
                    ret, frame = False, None
            if not ret or frame is None:
                break

            results = self._infer(frame)

            hoops: List[Tuple[float, float, float, float]] = []
            balls: List[Tuple[float, float, float]] = []

            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    cls_name = r.names[int(box.cls[0])].lower()
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    if "hoop" in cls_name or "rim" in cls_name:
                        hoops.append((x1, y1, x2, y2))
                    elif "basketball" in cls_name or "sports ball" in cls_name or cls_name == "ball":
                        balls.append((conf, (x1 + x2) / 2, (y1 + y2) / 2))

            target_hoop = self._update_target_hoop(hoops)
            if target_hoop is None:
                frame_idx += sample_every
                continue

            nearby_balls = self._balls_near_hoop(balls, target_hoop)
            if nearby_balls:
                hoop_w = max(1.0, target_hoop[2] - target_hoop[0])
                next_track_id = self._update_ball_tracks(
                    active_tracks=active_tracks,
                    candidates=nearby_balls,
                    frame_idx=frame_idx,
                    hoop=target_hoop,
                    history_gap_frames=history_gap_frames,
                    max_track_stale_frames=max_track_stale_frames,
                    max_match_distance=max(16.0, hoop_w * 2.2),
                    next_track_id=next_track_id,
                )

            self._prune_tracks(active_tracks, frame_idx, max_track_stale_frames)

            scoring_track = self._pick_scoring_track(
                active_tracks=active_tracks,
                frame_idx=frame_idx,
                hoop=target_hoop,
                min_gap=min_gap,
                max_track_stale_frames=max_track_stale_frames,
            )
            if scoring_track is not None and frame_idx - last_event_frame >= min_gap:
                track, conf = scoring_track
                events.append(
                    ShotEvent(
                        frame_idx=frame_idx,
                        timestamp=frame_idx / fps if fps > 0 else 0,
                        confidence=min(0.95, conf * 3.0),
                    )
                )
                last_event_frame = frame_idx
                track.last_scored_frame = frame_idx

            if frame_idx % 1500 == 0 and progress_callback:
                progress_callback(frame_idx, total)

            frame_idx += sample_every

        cap.release()
        return self._merge(events, fps)

    @staticmethod
    def _bbox_area(bbox: Tuple[float, float, float, float]) -> float:
        x1, y1, x2, y2 = bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @staticmethod
    def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0

        union = YoloBallDetector._bbox_area(a) + YoloBallDetector._bbox_area(b) - inter
        return inter / union if union > 0 else 0.0

    def _update_target_hoop(
        self, hoops: List[Tuple[float, float, float, float]]
    ) -> Optional[Tuple[float, float, float, float]]:
        if not hoops:
            return self._target_hoop

        if self._target_hoop is None:
            self._target_hoop = max(hoops, key=self._bbox_area)
            return self._target_hoop

        tx1, ty1, tx2, ty2 = self._target_hoop
        tcx = (tx1 + tx2) / 2
        tcy = (ty1 + ty2) / 2
        tw = max(1.0, tx2 - tx1)

        def match_score(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            iou = self._bbox_iou(self._target_hoop, bbox)
            dist = np.hypot(cx - tcx, cy - tcy)
            return iou, -dist / tw

        best_match = max(hoops, key=match_score)
        best_iou = self._bbox_iou(self._target_hoop, best_match)

        bx1, by1, bx2, by2 = best_match
        bcx = (bx1 + bx2) / 2
        bcy = (by1 + by2) / 2
        dist = np.hypot(bcx - tcx, bcy - tcy)

        if best_iou >= 0.08 or dist <= tw * 0.8:
            self._target_hoop = best_match
            return self._target_hoop

        # 若镜头切换导致旧篮筐丢失，才切换到显著更大的篮筐
        largest = max(hoops, key=self._bbox_area)
        if self._bbox_area(largest) >= self._bbox_area(self._target_hoop) * 1.8:
            self._target_hoop = largest

        return self._target_hoop

    @staticmethod
    def _balls_near_hoop(
        balls: List[Tuple[float, float, float]],
        hoop: Tuple[float, float, float, float],
    ) -> List[Tuple[float, float, float]]:
        hx1, hy1, hx2, hy2 = hoop
        hoop_cx = (hx1 + hx2) / 2
        hoop_cy = (hy1 + hy2) / 2
        hoop_w = max(1.0, hx2 - hx1)
        hoop_h = max(1.0, hy2 - hy1)

        candidates: List[Tuple[float, float, float, float]] = []

        for conf, bx, by in balls:
            if abs(bx - hoop_cx) > hoop_w * 1.6:
                continue
            if by < hy1 - hoop_h * 2.5 or by > hy2 + hoop_h * 3.0:
                continue

            dist = np.hypot(bx - hoop_cx, by - hoop_cy)
            score = (dist / hoop_w) - conf * 0.2
            candidates.append((score, conf, bx, by))

        candidates.sort(key=lambda item: item[0])
        return [(conf, bx, by) for _, conf, bx, by in candidates]

    @staticmethod
    def _pick_ball_near_hoop(
        balls: List[Tuple[float, float, float]],
        hoop: Tuple[float, float, float, float],
    ) -> Optional[Tuple[float, float, float]]:
        candidates = YoloBallDetector._balls_near_hoop(balls, hoop)
        return candidates[0] if candidates else None

    def _update_ball_tracks(
        self,
        active_tracks: Dict[int, BallTrack],
        candidates: List[Tuple[float, float, float]],
        frame_idx: int,
        hoop: Tuple[float, float, float, float],
        history_gap_frames: int,
        max_track_stale_frames: int,
        max_match_distance: float,
        next_track_id: int,
    ) -> int:
        assigned_track_ids: set[int] = set()

        for conf, bx, by in candidates:
            pos = self._ball_position((bx, by), hoop)
            best_track: Optional[BallTrack] = None
            best_dist = float("inf")

            for track in active_tracks.values():
                if track.track_id in assigned_track_ids:
                    continue
                if frame_idx - track.last_frame > max_track_stale_frames:
                    continue

                dist = np.hypot(bx - track.last_x, by - track.last_y)
                if dist <= max_match_distance and dist < best_dist:
                    best_dist = dist
                    best_track = track

            if best_track is None:
                active_tracks[next_track_id] = BallTrack(
                    track_id=next_track_id,
                    last_frame=frame_idx,
                    last_x=bx,
                    last_y=by,
                    observations=[(frame_idx, bx, by, pos, conf)],
                )
                assigned_track_ids.add(next_track_id)
                next_track_id += 1
                continue

            best_track.last_frame = frame_idx
            best_track.last_x = bx
            best_track.last_y = by
            best_track.observations.append((frame_idx, bx, by, pos, conf))
            cutoff = frame_idx - history_gap_frames
            best_track.observations = [item for item in best_track.observations if item[0] >= cutoff]
            assigned_track_ids.add(best_track.track_id)

        return next_track_id

    @staticmethod
    def _prune_tracks(
        active_tracks: Dict[int, BallTrack],
        frame_idx: int,
        max_track_stale_frames: int,
    ) -> None:
        stale_ids = [
            track_id
            for track_id, track in active_tracks.items()
            if frame_idx - track.last_frame > max_track_stale_frames
        ]
        for track_id in stale_ids:
            del active_tracks[track_id]

    def _pick_scoring_track(
        self,
        active_tracks: Dict[int, BallTrack],
        frame_idx: int,
        hoop: Tuple[float, float, float, float],
        min_gap: int,
        max_track_stale_frames: int,
    ) -> Optional[Tuple[BallTrack, float]]:
        scored_candidates: List[Tuple[float, BallTrack, float]] = []

        for track in active_tracks.values():
            if frame_idx - track.last_frame > max_track_stale_frames:
                continue
            if frame_idx - track.last_scored_frame < min_gap:
                continue
            if not self._is_scoring_track(track, hoop):
                continue

            conf_values = [item[4] for item in track.observations]
            max_conf = max(conf_values)
            avg_conf = float(sum(conf_values)) / len(conf_values)
            if max_conf < 0.01 or avg_conf < 0.006:
                continue

            continuity_bonus = min(len(track.observations), 8) * 0.02
            score = max_conf * 0.65 + avg_conf * 0.35 + continuity_bonus
            scored_candidates.append((score, track, max_conf))

        if not scored_candidates:
            return None

        _, track, conf = max(scored_candidates, key=lambda item: item[0])
        return track, conf

    @staticmethod
    def _is_scoring_track(
        track: BallTrack,
        hoop: Tuple[float, float, float, float],
    ) -> bool:
        observations = track.observations
        if len(observations) < 3:
            return False

        states = [item[3] for item in observations]
        if states[-1] != "below":
            return False

        below_idx = len(states) - 1
        above_indices = [i for i, state in enumerate(states[:below_idx]) if state == "above"]
        inside_indices = [i for i, state in enumerate(states[:below_idx]) if state == "inside"]

        if above_indices:
            first_reference = above_indices[0]
        elif inside_indices:
            first_reference = inside_indices[0]
        else:
            return False

        if below_idx - first_reference > 12:
            return False

        hx1, hy1, hx2, hy2 = hoop
        hoop_cx = (hx1 + hx2) / 2
        hoop_w = max(1.0, hx2 - hx1)
        hoop_h = max(1.0, hy2 - hy1)

        below_x = observations[below_idx][1]
        if abs(below_x - hoop_cx) > hoop_w * 1.35:
            return False

        vertical_drop = observations[below_idx][2] - observations[first_reference][2]
        if vertical_drop < hoop_h * 0.25:
            return False

        rim_hit_count = 0
        last_rim_hit_idx = -1
        for idx, (_, x, y, state, _) in enumerate(observations[first_reference:below_idx + 1], start=first_reference):
            if state == "inside":
                rim_hit_count += 1
                last_rim_hit_idx = idx
            elif (
                abs(x - hoop_cx) <= hoop_w * 1.3
                and hy1 - hoop_h * 0.35 <= y <= hy2 + hoop_h * 0.75
            ):
                rim_hit_count += 1
                last_rim_hit_idx = idx

        if rim_hit_count < 2:
            return False
        if last_rim_hit_idx < below_idx - 3:
            return False

        tail = observations[max(0, below_idx - 3):below_idx + 1]
        ys = [item[2] for item in tail]
        y_tolerance = hoop_h * 0.22
        if any(next_y + y_tolerance < current_y for current_y, next_y in zip(ys, ys[1:])):
            return False

        return True

    @staticmethod
    def _ball_position(
        ball: Tuple[float, float],
        hoop: Tuple[float, float, float, float],
    ) -> str:
        _, by = ball
        _, hy1, _, hy2 = hoop
        hoop_h = max(1.0, hy2 - hy1)

        if by < hy1 + hoop_h * 0.15:
            return "above"
        if by <= hy2 + hoop_h * 0.35:
            return "inside"
        return "below"

    def _merge(self, events: List[ShotEvent], fps: float) -> List[ShotEvent]:
        if not events:
            return events
        events = [e for e in events if e.confidence >= 0.3]
        if not events:
            return events
        events.sort(key=lambda e: e.frame_idx)
        merged, cur = [], [events[0]]
        gap = int(4.0 * fps) if fps > 0 else 120
        for e in events[1:]:
            if e.frame_idx - cur[-1].frame_idx <= gap:
                cur.append(e)
            else:
                merged.append(max(cur, key=lambda x: x.confidence))
                cur = [e]
        if cur:
            merged.append(max(cur, key=lambda x: x.confidence))
        return merged
