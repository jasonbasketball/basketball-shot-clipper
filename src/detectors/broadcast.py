"""针对底部居中比分条的直播录像。先验证版式，再在计分前的画面中找球。

不识别队名或数字，也不把计分时刻当作进球时间。版式不符、叠层断续、
没有足够的独立变化或无法在篮筐处复核时，交回常规检测器。
"""
from __future__ import annotations

import cv2
import numpy as np

SIZE = (720, 324)  # 仅分析副本归一化，成片始终读原片
LOOKBACK = 14.0   # 记分员可能在下一回合才补分


def strip_features(frame):
    if frame.shape[:2] != SIZE[::-1]:
        frame = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
    strip = frame[290:320, 300:430]
    clock = strip[5:25, 52:87].max(axis=2)
    if not (.50 < (clock < 40).mean() < .90 and .04 < (clock > 175).mean() < .32):
        return None
    # 取最小颜色通道以分离白字，消除半透明背景和压缩引起的亮度漂移。
    digits = np.stack([strip[9:21, x:x+16].min(axis=2) for x in (21, 101)])
    low, high = np.percentile(digits, (40, 96), axis=(1, 2), keepdims=True)
    if (high - low).min() < 65:
        return None
    return np.clip((digits - low) / (high - low), 0, 1).astype(np.float32)


def score_changes(samples):
    """5 Hz 左右采样。比较前后各两秒的中值，仅接受单侧持久变化。"""
    width = 10
    valid = np.array([s is not None for s in samples])
    if len(samples) < 2 * width or valid.mean() < .94:
        return []
    digits = np.stack([s if s is not None else np.zeros((2, 12, 16), np.float32)
                       for s in samples])
    windows = np.lib.stride_tricks.sliding_window_view(digits, width, axis=0)
    # 分批计算，避免长视频把整条滑动窗口复制到内存中。
    smooth = np.concatenate([np.median(windows[i:i+300], axis=-1)
                             for i in range(0, len(windows), 300)])
    diff = np.square(smooth[width:] - smooth[:-width]).sum(axis=(2, 3))
    power = diff.max(axis=1)
    complete = np.convolve(valid.astype(int), np.ones(2*width), mode="valid") == 2*width
    peaks = np.flatnonzero(complete & (power >= 2.1) & (diff.min(axis=1) < 1.5))
    changes = []
    for group in np.split(peaks, np.flatnonzero(np.diff(peaks) > width) + 1):
        if not group.size or group[-1] - group[0] > width * 2:
            continue
        best = group[power[group].argmax()]
        # 变化峰有时为平台，取接近峰值的中点。
        changes.append(int(np.median(group[power[group] >= power[best] * .95])) + width)
    return changes


def find_updates(path, fps, total, progress):
    step = max(1, round(fps / 5))
    cap = cv2.VideoCapture(path)
    samples = []
    try:
        for i in range(total):
            if not cap.grab():
                break
            if i % step:
                continue
            ok, frame = cap.retrieve()
            samples.append(strip_features(frame) if ok else None)
            if len(samples) == 30 and sum(x is not None for x in samples) < 20:
                return []
            if progress and len(samples) % 200 == 0:
                progress(i, total)
    finally:
        cap.release()
    changes = score_changes(samples)
    # 拒绝计时器、频繁闪烁的字幕及偶然出现的近似版式。
    if len(changes) < 2 or len(changes) > len(samples) * step / fps / 6:
        return []
    return [i * step for i in changes]


def _rim(frame, model):
    # 两端球场上下排列，右筐镜像至左筐方向，增加小篮筐在模型输入中的像素数。
    tiled = np.vstack([frame[:, :400], frame[:, 320:][:, ::-1]])
    for det in model.detect(tiled, conf=.10, classes=(1,)):
        x1, y, x2, bottom = det.box
        if y >= 210:
            x1, x2, y, bottom = 720-x2, 720-x1, y-210, bottom-210
        if 9 <= x2-x1 <= 80 and 8 <= y < bottom <= 210:
            return round((x1+x2)/2), round(y), round(x2-x1), det.conf
    return None


def _stabilize(frames, rate, model):
    """用前后短时间内最可信的篮板作模板，逐帧校正手持横摇。"""
    anchors = {}
    for i in range(0, len(frames), max(1, round(rate * .6))):
        rim = _rim(frames[i], model)
        if rim:
            x, y, w, conf = rim
            ref = cv2.getRectSubPix(frames[i], (3*w, 3*w), (x, y))
            anchors[i] = (x, y, w, conf, cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY))
    crops = np.zeros((len(frames), 60, 40, 3), np.uint8)
    valid = np.zeros(len(frames), dtype=bool)
    if not anchors:
        return crops, valid
    for i, frame in enumerate(frames):
        j = min(anchors, key=lambda k: abs(k-i) - anchors[k][3] * rate * .13)
        if abs(j-i) > 1.5 * rate:
            continue
        x, y, w, _, ref = anchors[j]
        area = cv2.getRectSubPix(frame, (7*w, 5*w), (x, y))
        matches = cv2.matchTemplate(cv2.cvtColor(area, cv2.COLOR_BGR2GRAY), ref,
                                    cv2.TM_CCOEFF_NORMED)
        _, quality, _, (u, v) = cv2.minMaxLoc(matches)
        if quality < .67:
            continue
        center = (x+u-2*w, y+v-w + .15*w)
        crops[i] = cv2.resize(cv2.getRectSubPix(frame, (2*w, 3*w), center), (40, 60))
        valid[i] = True
    return crops, valid


def _crossings(crops, valid, rate):
    """按筐上、筐口、网下的时间顺序给移动橙色目标打分，减去静态红筐和招牌。"""
    blue, green, red = crops.astype(np.float32).transpose(3, 0, 1, 2)
    orange = np.maximum(np.minimum(red-blue, (red-green)*1.6) - 25, 0)
    n = len(crops)
    responses = np.zeros((n, 3))
    offsets = {round(k * rate / 30) for k in (-11, -8, -5, 6, 9, 12)} - {0}
    for i in range(n):
        if not valid[i]:
            continue
        neighbors = [i+k for k in offsets if 0 <= i+k < n and valid[i+k]]
        if len(neighbors) < 2:
            continue
        background = np.median(orange[neighbors], axis=0)
        moving = cv2.blur(np.maximum(0, orange[i] - background), (7, 7))
        responses[i] = (moving[3:24, 4:36].max(), moving[24:37, 13:27].max(),
                        moving[37:56, 9:31].max())
    scores = np.zeros(n)
    gap = max(1, round(.23 * rate))
    for i in range(gap, n-gap):
        above = responses[i-gap:i, 0].max()
        rim = responses[i, 1]
        below = responses[i+1:i+gap+1, 2].max()
        if rim >= 8 and max(above, below) >= 10:
            scores[i] = (.4*min(above, rim) + .3*rim + .2*above
                         + .35*min(rim, below) + .1*below)
    return scores


def locate_plays(path, fps, updates, model, sensitivity, progress):
    """返回 (帧号, 计分帧号, 筐边运动得分)。无可靠匹配时标记为待复核。"""
    cap = cv2.VideoCapture(path)
    step = max(1, round(fps / 30))
    threshold = {"strict": 35, "balanced": 24, "sensitive": 18}.get(sensitivity, 24)
    plays = []
    previous = 0
    try:
        for count, update in enumerate(updates, 1):
            start = max(previous, update - round(LOOKBACK * fps))
            previous = update
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            frames = []
            for fi in range(start, update):
                if not cap.grab():
                    break
                if (fi-start) % step == 0:
                    ok, image = cap.retrieve()
                    if not ok:
                        break
                    if image.shape[:2] != SIZE[::-1]:
                        image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
                    frames.append(image[:210].copy())
            if len(frames) >= 3:
                patches, valid = _stabilize(frames, fps/step, model)
                scores = _crossings(patches, valid, fps/step)
                # 优先近期候选，但允许记分员延迟十余秒补分。
                rank = scores - .9 * (len(frames)-np.arange(len(frames))) * step/fps
                best = int(rank.argmax())
                if scores[best] >= threshold:
                    plays.append((start+best*step, update, float(scores[best])))
                elif sensitivity != "strict":
                    plays.append((max(start, update-round(2*fps)), update, 0.0))
            if progress:
                progress(count, len(updates))
    finally:
        cap.release()
    if sum(score > 0 for _, _, score in plays) < len(updates) * .5:
        return []
    return plays
