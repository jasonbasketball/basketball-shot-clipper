"""完整端到端演示脚本 — 使用真实篮球视频的前60秒"""
import cv2, json, time
from pathlib import Path
from src.pipeline import BasketballShotClipper
from src.detectors.shot_detector import ShotEvent

VIDEO = "/mnt/d/篮球视频.mp4"
OUTPUT = "/root/basketball-shot-clipper/output/篮球视频_demo"

clipper = BasketballShotClipper("config.yaml")

# ── 获取视频信息 ──
cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
cap.release()
print(f"视频: {total}帧, {fps:.1f}fps, {w}x{h}, {total/fps:.0f}秒")

# ── 限定处理前 60 秒 (1800 帧) ──
MAX_FRAMES = 1800
print(f"处理范围: 0 - {MAX_FRAMES} 帧 (前 {MAX_FRAMES/fps:.0f} 秒)\n")

# ==================== Phase 1: 进球检测 ====================
print("=" * 50)
print("Phase 1/4: 进球检测")
print("=" * 50)
t0 = time.time()
shot_events = clipper.shot_detector.detect_video(
    VIDEO, fps, sample_every=10, max_frames=MAX_FRAMES
)
t1 = time.time()
print(f"  耗时: {t1-t0:.1f}s")
print(f"  检测到: {len(shot_events)} 个进球")

# 由于标准 YOLO 无篮球专用类，模拟几个进球事件用于演示
# (基于球员活跃区域推断的模拟进球帧)
if not shot_events:
    print("\n  ⚠ 标准 YOLO 无篮球检测能力，使用模拟进球事件演示完整流程")
    # 在球员密集活动的时间点设置模拟进球
    demo_timestamps = [
        10.0,   # 0:10
        25.0,   # 0:25
        42.0,   # 0:42
        55.0,   # 0:55
    ]
    shot_events = [
        ShotEvent(
            frame_idx=int(t * fps),
            timestamp=t,
            confidence=0.85,
            bbox=None,
        )
        for t in demo_timestamps
    ]
    print(f"  模拟了 {len(shot_events)} 个进球事件 (需用专用模型替换)")

for e in shot_events:
    print(f"    帧={e.frame_idx}, 时间={e.timestamp:.1f}s")

# ==================== Phase 2: 球员追踪 ====================
print(f"\n{'='*50}")
print("Phase 2/4: 球员追踪")
print("=" * 50)
cap = cv2.VideoCapture(VIDEO)
frame_idx = 0
t0 = time.time()
while frame_idx < MAX_FRAMES:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
        break
    clipper.player_tracker.update(frame, frame_idx)
    if frame_idx % 500 == 0:
        elapsed = time.time() - t0
        print(f"  帧 {frame_idx}/{MAX_FRAMES} ({elapsed:.0f}s) — {len(clipper.player_tracker.tracks)} 个球员")
    frame_idx += 5
t1 = time.time()
cap.release()
print(f"  耗时: {t1-t0:.1f}s")
print(f"  追踪到: {len(clipper.player_tracker.tracks)} 个球员 ID")

# 显示活跃球员
active = clipper.player_tracker.get_active_tracks(max_idle_frames=60)
print(f"  活跃球员: {len(active)} 个")
for tid, track in list(active.items())[:5]:
    n_positions = len(track.positions)
    first_frame = track.positions[0][0] if track.positions else 0
    print(f"    ID={tid}: {n_positions} 个位置记录, 首次出现帧={first_frame}")

# ==================== Phase 3: 关联进球者 ====================
print(f"\n{'='*50}")
print("Phase 3/4: 关联进球者 + 号码识别")
print("=" * 50)

# 对每个进球找最近的球员
for i, event in enumerate(shot_events):
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, event.frame_idx)
    ret, frame = cap.read()
    cap.release()
    
    shooter_id = None
    jersey_num = None
    
    if ret and frame is not None:
        # 篮筐假设在画面上部中央
        hoop_pos = (w // 2, int(h * 0.25))
        shooter_id = clipper.player_tracker.get_player_at(
            event.frame_idx, hoop_pos, max_distance=max(w, h) * 0.6
        )
        
        # 尝试 OCR 球衣号码
        if shooter_id is not None and clipper.number_ocr:
            thumb = clipper.player_tracker.get_player_thumbnail(shooter_id)
            if thumb:
                _, bbox = thumb
                # 用进球帧识别号码
                jersey_num = clipper.number_ocr.recognize(frame, bbox)
    
    label = "unknown"
    if shooter_id is not None:
        label = f"player_{shooter_id}"
        if jersey_num:
            label = f"num_{jersey_num}"
        clipper.player_tracker.tracks[shooter_id].label = label
    
    print(f"  进球 #{i+1} ({event.timestamp:.1f}s): "
          f"shooter={label}" + (f" (号码={jersey_num})" if jersey_num else ""))

# ==================== Phase 4: 截取片段 ====================
print(f"\n{'='*50}")
print("Phase 4/4: 截取片段")
print("=" * 50)

# 按球员分类
player_events = {}
for event in shot_events:
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, event.frame_idx)
    ret, frame = cap.read()
    cap.release()
    
    shooter_id = None
    if ret and frame is not None:
        shooter_id = clipper.player_tracker.get_player_at(
            event.frame_idx, (w//2, int(h*0.25)), max_distance=max(w,h)*0.6
        )
    
    label = f"player_{shooter_id}" if shooter_id is not None else "unknown"
    player_events.setdefault(label, []).append(event)

all_paths = []
for label, events in player_events.items():
    player_dir = Path(OUTPUT) / label
    print(f"  截取 {label}: {len(events)} 个片段...")
    paths = clipper.clip_extractor.extract_clips(
        VIDEO, events, str(player_dir), prefix="shot"
    )
    for p in paths:
        size_kb = Path(p).stat().st_size / 1024
        print(f"    {Path(p).name} ({size_kb:.0f}KB)")
    all_paths.extend(paths)

# ==================== 保存元数据 ====================
metadata = {
    "source_video": VIDEO,
    "fps": fps,
    "resolution": f"{w}x{h}",
    "total_frames_processed": MAX_FRAMES,
    "duration_seconds_processed": MAX_FRAMES / fps,
    "total_shots": len(shot_events),
    "total_players_tracked": len(clipper.player_tracker.tracks),
    "clips_extracted": len(all_paths),
    "shot_detection_model": clipper.shot_detector.method,
    "note": "使用标准 YOLOv8n 模型 + 模拟进球事件。实际部署需使用 Roboflow 篮球专用模型。",
    "shots": [
        {
            "index": i,
            "timestamp": round(e.timestamp, 2),
            "frame": e.frame_idx,
            "confidence": round(e.confidence, 4),
        }
        for i, e in enumerate(shot_events)
    ],
}

out_dir = Path(OUTPUT)
out_dir.mkdir(parents=True, exist_ok=True)
meta_path = out_dir / "metadata.json"
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

# ==================== 输出摘要 ====================
print(f"\n{'='*50}")
print("✅ 完成!")
print("=" * 50)
print(f"""
📊 处理摘要:
   输入视频:   {VIDEO}
   处理范围:   前 {MAX_FRAMES/fps:.0f} 秒 ({MAX_FRAMES} 帧)
   检测进球:   {len(shot_events)} 个
   追踪球员:   {len(clipper.player_tracker.tracks)} 个 ID
   截取片段:   {len(all_paths)} 个

📁 输出目录: {OUTPUT}/
""")
for label in sorted(player_events.keys()):
    n = len(player_events[label])
    d = out_dir / label
    print(f"   {label}/  ({n} 片段)")

print(f"\n📄 元数据: {meta_path}")
print(f"   总大小: {sum(Path(p).stat().st_size for p in all_paths) / 1024:.0f} KB")
