"""进球检测 — 固定机位网动 + 下穿轨迹判别

原理 (适用于固定机位、近筐在画面中较大的视频):
1. 手工/配置标定每个机位段的网 ROI (紧框住篮网)
2. 逐帧算网 ROI 帧差能量, 球穿网时出尖峰 -> 候选事件
3. 对每个候选, 在扩展 ROI 内追踪扰动质心:
   - travel (质心纵向行程) >= 40px: 排除人手/抖动/微光噪
   - down   (末段质心 - 初段质心) >= 18px: 必须单向向下, 排除封盖/跳人
   球穿网 = 扰动从筐高度单向移动到网底以下, 行程接近 ROI 全高
4. 输出 ShotEvent 列表

性能: 帧读取走 ffmpeg 管道 (解码+裁切+灰度在 ffmpeg 内完成, 比 cv2 快 ~2x),
      管道不可用时回退 cv2。本分辨率下 GPU 解码/编码实测无收益, 不使用。

标定: GUI 里预览拖框选网 ROI (写入 config.yaml 的 per_video),
或直接编辑 config.yaml 的 default_segments / per_video。
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ShotEvent:
    frame_idx: int
    timestamp: float
    confidence: float
    method: str
    detail: Optional[dict] = None


DIFF_THR = 25          # 帧差二值化阈值
PEAK_K = 6.0           # 能量峰 robust 阈值 (median + K*MAD)
PEAK_MIN_E = 1.4       # 能量峰绝对下限: 2917 实测真进球 199.6s 能量仅 1.43 (空心入网扰动小);
                       # 低于 1.4 的候选轨迹判别全部 (0,0) 自动拒绝, 只是多算一次轨迹
MIN_GAP = 2.0          # 候选峰最小间隔(秒)
TRAVEL_MIN = 25.0      # 质心行程下限 (px, 扩展 ROI 内): 宽窗口下真进球均 ≥29.8
DOWN_MIN = 12.0        # 滑动最强持续下落下限 (px): 封盖/抢板为负, 人手干扰 ≈0
RATIO_MIN = 0.5        # down/travel 下限: 真进球下落是窗口主旋律 (≥0.66),
                       # 封盖/跳人只是主上升途中的小回落 (<0.42)
ENERGY_OVERRIDE = 25.0 # 能量超过此值直接放行: 扣篮拽网/挂框时质心震荡,
                       # 持续下落被切碎导致 ratio 偏低 (如 904.4 energy 59 是篮板级接触)


def _resolve_ffmpeg() -> str:
    return shutil.which("ffmpeg") or "ffmpeg"


class NetRippleDetector:
    """segments: list of (until_seconds or None, net_roi(x1,y1,x2,y2))，按时间升序。"""

    def __init__(self, segments: list):
        # 扩展 ROI: 网上一点到网底以下, 宽度放宽 — 供质心追踪
        self.segments = []
        for until, (x1, y1, x2, y2) in segments:
            self.segments.append({
                "until": until,
                "net": (x1, y1, x2, y2),
                "ext": (x1 - 14, y1 - 10, x2 + 14, y2 + 38),
            })
        self._ffmpeg = _resolve_ffmpeg()

    def _segment_for(self, t: float) -> dict:
        for seg in self.segments:
            if seg["until"] is None or t < seg["until"]:
                return seg
        return self.segments[-1]

    # ---- ffmpeg 管道: 输出指定时间窗内某 ROI 的灰度帧序列 ----
    def _iter_roi_gray(self, video_path: str, start_t: float, end_t: Optional[float],
                       roi: Tuple[int, int, int, int]) -> Iterator[np.ndarray]:
        """yield 灰度 ROI 帧 (h,w) uint8。失败时 yield 0 帧 (调用方负责回退)。"""
        x1, y1, x2, y2 = roi
        w, h = x2 - x1, y2 - y1
        cmd = [self._ffmpeg, "-v", "error", "-ss", f"{max(0.0, start_t):.3f}"]
        if end_t is not None:
            cmd += ["-to", f"{end_t:.3f}"]
        cmd += [
            "-i", video_path,
            "-vf", f"crop={w}:{h}:{x1}:{y1},format=gray",
            "-f", "rawvideo", "pipe:1",
        ]
        frame_size = w * h
        chunk_frames = 256  # 大块读取, 避免逐帧小读 syscall 开销
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except (OSError, FileNotFoundError):
            return
        assert proc.stdout is not None
        try:
            while True:
                buf = proc.stdout.read(frame_size * chunk_frames)
                if not buf:
                    break
                n_full = len(buf) // frame_size
                for i in range(n_full):
                    off = i * frame_size
                    yield np.frombuffer(buf, dtype=np.uint8, count=frame_size, offset=off).reshape(h, w)
                if len(buf) < frame_size * chunk_frames:
                    break  # EOF (尾部不足一帧的字节直接丢弃)
        finally:
            proc.stdout.close()
            proc.wait()

    # ---- 第一阶段: 全视频能量扫描, 找候选峰 ----
    # 注: 扫描坚持走 cv2 解码 — ffmpeg 管道的灰度转换/帧对齐与 cv2 有系统性差异,
    # 会导致阈值边缘的候选翻转 (实测丢真进球、新增误检), 不值得为 ~18s 冒正确性风险。
    def _scan_energy(self, video_path: str, cap, fps: float, total_frames: int, progress_callback=None) -> np.ndarray:
        return self._scan_energy_cv2(cap, fps, total_frames, progress_callback)

    def _scan_energy_cv2(self, cap, fps: float, total_frames: int, progress_callback=None) -> np.ndarray:
        energy = np.zeros(total_frames, dtype=np.float32)
        prev = None
        prev_roi = None
        idx = 0
        while idx < total_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            seg = self._segment_for(t)
            x1, y1, x2, y2 = seg["net"]
            if prev is not None and prev_roi != (x1, y1, x2, y2):
                prev = None  # 机位切换
            g = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            if prev is not None:
                energy[idx] = float(np.mean(np.abs(g.astype(np.int16) - prev.astype(np.int16))))
            prev = g
            prev_roi = (x1, y1, x2, y2)
            idx += 1
            if progress_callback and idx % 2000 == 0:
                progress_callback(idx, total_frames)
        return energy[:idx]

    @staticmethod
    def _find_peaks(energy: np.ndarray, fps: float) -> List[Tuple[int, float]]:
        if len(energy) == 0:
            return []
        med = float(np.median(energy))
        mad = float(np.median(np.abs(energy - med))) + 1e-6
        thr = max(med + PEAK_K * mad, PEAK_MIN_E)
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
        # 最小间隔合并, 保留能量大的
        merged: List[Tuple[int, float]] = []
        for fi, e in peaks:
            if merged and (fi - merged[-1][0]) / fps < MIN_GAP:
                if e > merged[-1][1]:
                    merged[-1] = (fi, e)
            else:
                merged.append((fi, e))
        return merged

    # ---- 第二阶段: 质心轨迹判别 ----
    def _travel_and_down(self, video_path: str, cap, fps: float, peak_frame: int, ext_roi) -> Tuple[float, float]:
        rows = self._rows_cv2(cap, fps, peak_frame, ext_roi)
        if len(rows) < 3:
            t = peak_frame / fps
            rows = self._rows_pipe(video_path, t, ext_roi)
        return self._rows_to_feats(rows, fps)

    @staticmethod
    def _rows_to_feats(rows: List[float], fps: float) -> Tuple[float, float]:
        """travel = 质心行程; down = 窗口内任意 0.2~0.9s 子段的最强持续下落.

        用滑动最强下落代替固定的"末3帧-初3帧": 球穿网的下落发生在窗口内某一小段,
        固定首尾会被窗口另一端的球员运动污染 (宽窗口在小网视频上把真进球 down
        算成负值; 窄窗口在大网视频上切掉下落行程)。滑动取 max 两种场景都对。
        """
        if len(rows) < 5:
            return 0.0, 0.0
        travel = float(max(rows) - min(rows))
        # 安静事件 rows 很短 (很多帧扰动不足被过滤), 平滑窗/子段长度必须按实际长度收缩,
        # 否则没有任何子段满足约束 -> down 恒 0, 真进球被误杀 (585.8 的教训)
        w = max(1, min(int(0.2 * fps), len(rows) // 3))
        sm = np.convolve(np.asarray(rows, dtype=np.float64), np.ones(w) / w, mode="valid")
        n = len(sm)
        lo = max(1, min(int(0.2 * fps), n // 3))
        hi = max(lo, min(int(1.2 * fps), n - 1))
        best = 0.0
        for i in range(n):
            j0, j1 = i + lo, min(i + hi, n - 1)
            if j1 <= i:
                break
            if j0 > j1:
                continue
            m = float(sm[j0:j1 + 1].max() - sm[i])
            if m > best:
                best = m
        return travel, best

    @staticmethod
    def _rows_from_gray_frames(frames: Iterator[np.ndarray]) -> List[float]:
        rows: List[float] = []
        prev = None
        for g in frames:
            if prev is not None:
                d = np.abs(g.astype(np.int16) - prev.astype(np.int16)).astype(np.uint8)
                mask = (d > DIFF_THR).astype(np.uint8)
                if int(mask.sum()) >= 8:
                    ys, _ = np.nonzero(mask)
                    rows.append(float(ys.mean()))
            prev = g
        return rows

    def _rows_pipe(self, video_path: str, t: float, ext_roi) -> List[float]:
        return self._rows_from_gray_frames(
            self._iter_roi_gray(video_path, t - 1.0, t + 0.65, ext_roi)
        )

    def _rows_cv2(self, cap, fps: float, peak_frame: int, ext_roi) -> List[float]:
        x1, y1, x2, y2 = ext_roi
        # 宽窗口 (-1.0s, +0.6s): 球从入网前 ~1s 开始追踪, 才能覆盖完整下落行程
        # (窄窗口实测把 216.7/275.2/461.2/504.4 等真进球的 travel 切到 40 以下)
        f0 = max(0, int(peak_frame - 1.0 * fps))
        f1 = int(peak_frame + 0.6 * fps)

        def gen():
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)  # 单次 seek 后顺序读 (逐帧 seek 会慢 ~10x)
            for _ in range(f0, f1 + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                yield cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

        return self._rows_from_gray_frames(gen())

    REFINE_SLICE_S = 30.0    # 大 ROI 精定位的分片长度(秒): 片越短, 网位置切换边界越精确
    REFINE_SWITCH_GAIN = 0.15  # 单切换点增益 > 15% 总能量才判定网位置中途变化

    def _refine_large_roi(self, video_path: str, fps: float, total_frames: int,
                          roi: Tuple[int, int, int, int], progress_callback=None) -> List[Tuple[Optional[float], Tuple[int, int, int, int]]]:
        """大 ROI 分片网格能量定位, 返回 segments [(until, 紧框ROI), ...].

        原理: 球穿过网时网的位置帧差能量最高. 整段视频累加取全局最高网格簇 = 主网位
        (球员全场跑动能量互相抵消, 网固定不动能量持续累加, 全局定位最稳);
        再屏蔽主簇找第二簇 — 若视频中途换了机位/换边 (如 49fc 前后半场网位置不同),
        第二簇就是另一个网位。每 30s 一片比较两簇能量, 挑战簇持续占优才切换,
        避免把球员瞬时聚集误判成网位置变化 (2917 篮下球员簇最高 1.53x 不会触发,
        49fc 换边 1.35-2.49x 持续整场会触发)。
        """
        x1, y1, x2, y2 = roi
        w, h = x2 - x1, y2 - y1
        if w * h <= 5000:  # 已经够小 (~70x70), 不需要精确定位
            return [(None, roi)]
        GS = 30
        cols = w // GS
        rows = h // GS
        if cols == 0 or rows == 0:
            return [(None, roi)]
        duration = total_frames / fps if fps else 0.0
        n_slices = max(1, int(np.ceil(duration / self.REFINE_SLICE_S)))
        energy = np.zeros((n_slices, rows, cols), dtype=np.float64)
        cap = cv2.VideoCapture(video_path)
        prev = None
        idx = 0
        while idx < total_frames:
            ok, frame = cap.read()
            if not ok:
                break
            s = min(int((idx / fps) / self.REFINE_SLICE_S), n_slices - 1)
            sub = frame[y1:y1 + rows * GS, x1:x1 + cols * GS]
            g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
            if prev is not None:
                d = np.abs(g.astype(np.int16) - prev.astype(np.int16))
                hh, ww = d.shape
                rr, cc = hh // GS, ww // GS
                if rr > 0 and cc > 0:
                    energy[s, :rr, :cc] += d[:rr * GS, :cc * GS].reshape(rr, GS, cc, GS).sum(axis=(1, 3))
            prev = g
            idx += 1
            if progress_callback and idx % 5000 == 0:
                progress_callback(idx, total_frames)
        cap.release()
        if idx == 0:
            return [(None, roi)]

        # 全局定位 (整段视频能量总和最高的网格簇) — 球员在整个视频里到处动,
        # 能量会相互抵消; 网固定不动, 进球能量持续累加, 全局定位最稳
        total_e = energy.sum(axis=0)
        global_cells, global_roi = self._top_cells(total_e, x1, y1, x2, y2, GS)
        global_max = float(total_e.max()) or 1.0

        # 屏蔽全局簇(含一圈邻居)找第二簇 = 可能的另一个网位 (换机位/换边)
        masked = total_e.copy()
        for r, c in global_cells:
            masked[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = 0
        second_cells, second_roi = self._top_cells(masked, x1, y1, x2, y2, GS)
        second_max = float(masked.max())
        if second_max < global_max * 0.25:
            # 单网位视频: 第二簇太弱, 直接全场用全局定位
            return [(None, tuple(int(v) for v in global_roi))]

        # 双网位: 单切换点最大增益模型 — 找时刻 T 使 "T 前用簇A + T 后用簇B"
        # 的总能量最大。两个方向都试, 增益显著才认为网位置真的中途变了。
        # (逐片滞回会被 30s 粒度的噪声翻转; 换边是持续整场的结构性变化,
        #  全局最优切换点不受单片噪声影响。49fc: T≈450s; 2917: 球员簇增益不显著)
        e1 = np.array([sum(float(energy[s][r, c]) for r, c in global_cells) for s in range(n_slices)])
        e2 = np.array([sum(float(energy[s][r, c]) for r, c in second_cells) for s in range(n_slices)])

        def best_switch(early: np.ndarray, late: np.ndarray):
            """T 前用 early, T 后用 late, 返回 (最大增益, T). 增益相对于全场只用 late."""
            diff = early - late
            cum = np.concatenate(([0.0], np.cumsum(diff)))
            total_late = float(late.sum())
            best_t = int(np.argmax(cum))
            return float(cum[best_t]), best_t, total_late

        g_fwd, t_fwd, tot1 = best_switch(e2, e1)   # 前 second 后 global
        g_bwd, t_bwd, tot2 = best_switch(e1, e2)   # 前 global 后 second
        if g_fwd >= g_bwd:
            gain, bt, base, early_roi, late_roi = g_fwd, t_fwd, tot1, second_roi, global_roi
        else:
            gain, bt, base, early_roi, late_roi = g_bwd, t_bwd, tot2, global_roi, second_roi
        if 0 < bt < n_slices and gain > self.REFINE_SWITCH_GAIN * max(base, 1.0):
            # 显著切换: 两段
            chosen = [early_roi] * bt + [late_roi] * (n_slices - bt)
        else:
            return [(None, tuple(int(v) for v in global_roi))]

        def _close(a, b) -> bool:
            # 中心距 < 20px 视为同一位置
            acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
            bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            return abs(acx - bcx) < 20 and abs(acy - bcy) < 20

        # 合并相邻同位置的片为一段 (合并时必须把段结束时间往后延, 否则段会被截断在第一片)
        segments: List[list] = []
        for s, r in enumerate(chosen):
            end_t = min((s + 1) * self.REFINE_SLICE_S, duration)
            if segments and _close(segments[-1][1], r):
                segments[-1][0] = end_t
                continue
            segments.append([end_t, r])
        segments[-1][0] = None
        return [(u, tuple(int(v) for v in r)) for u, r in segments]

    @staticmethod
    def _top_cells(e: np.ndarray, x1: int, y1: int, x2: int, y2: int, GS: int):
        """能量最高网格 + 相邻 >50% 网格, 返回 (cell集合, 紧框ROI)."""
        rows, cols = e.shape
        r0, c0 = np.unravel_index(np.argmax(e), e.shape)
        max_e = float(e[r0, c0])
        cells = {(int(r0), int(c0))}
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r0 + dr, c0 + dc
            if 0 <= nr < rows and 0 <= nc < cols and e[nr, nc] > max_e * 0.5:
                cells.add((int(nr), int(nc)))
        rs = [r for r, _ in cells]
        cs = [c for _, c in cells]
        nx1 = x1 + min(cs) * GS - 4
        ny1 = y1 + min(rs) * GS - 8
        nx2 = x1 + (max(cs) + 1) * GS + 4
        ny2 = y1 + (max(rs) + 1) * GS + 8
        return cells, (max(x1, nx1), max(y1, ny1), min(x2, nx2), min(y2, ny2))

    def detect_video(self, video_path: str, fps: float, sample_every: int = 1,
                     progress_callback=None, max_frames: Optional[int] = None) -> List[ShotEvent]:
        cap = cv2.VideoCapture(video_path)
        real_fps = cap.get(cv2.CAP_PROP_FPS) or fps or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if max_frames:
            total = min(total, int(max_frames))

        # 大 ROI 先做分片网格能量定位 (用户框大概位置时, 自动缩小到紧框;
        # 每 60s 一片独立定位, 兼容网位置中途变化)
        refined_segments = []
        for seg in self.segments:
            x1, y1, x2, y2 = seg["net"]
            if (x2 - x1) * (y2 - y1) > 5000:
                for until, r in self._refine_large_roi(video_path, real_fps, total, seg["net"], progress_callback):
                    refined_segments.append({
                        "until": until if until is not None else seg["until"],
                        "net": r,
                        "ext": (r[0] - 14, r[1] - 10, r[2] + 14, r[3] + 38),
                    })
            else:
                refined_segments.append(seg)
        self.segments = refined_segments

        energy = self._scan_energy(video_path, cap, real_fps, total, progress_callback)
        peaks = self._find_peaks(energy, real_fps)

        events: List[ShotEvent] = []
        for fi, e in peaks:
            t = fi / real_fps
            seg = self._segment_for(t)
            travel, down = self._travel_and_down(video_path, cap, real_fps, fi, seg["ext"])
            ratio = (down / travel) if travel > 0 else 0.0
            if travel >= TRAVEL_MIN and down >= DOWN_MIN and (ratio >= RATIO_MIN or e >= ENERGY_OVERRIDE):
                # base 0.60: 过了轨迹判别的都是真碰筐事件, 保证不低于 config 的 min_confidence 默认 0.60
                conf = min(0.99, 0.60 + e / 40.0)
                events.append(ShotEvent(frame_idx=fi, timestamp=t, confidence=conf, method="net_ripple",
                                        detail={"energy": round(float(e), 2),
                                                "travel": round(travel, 1),
                                                "down": round(down, 1),
                                                "ratio": round(ratio, 2)}))
        cap.release()
        return events
