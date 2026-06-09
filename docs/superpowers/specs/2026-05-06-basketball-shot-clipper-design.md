# Basketball Shot Clipper Desktop Design

## Summary

Build a desktop basketball video analysis application that imports a single long basketball video, automatically detects made shots, extracts made-shot clips, and groups those clips by the same person. The first release targets local/offline processing, uses automatic hoop-based made-shot detection, and validates the end-to-end workflow against the real sample video `D:\篮球视频.mp4`.

## Audience

- Primary user: a non-technical or lightly technical basketball video owner who wants usable highlight clips without manual editing.
- Secondary user: a developer extending the current `basketball-shot-clipper` pipeline into a desktop product.

## Goals

- Let a user import one complete basketball game or training video into a desktop application.
- Detect made-shot moments automatically from the video itself rather than relying on manual confirmation.
- Extract playable clips around each detected made shot.
- Group clips by the same person, using automatic clustering rather than hard-coded names.
- Make the result reviewable and exportable from a desktop interface.
- Prove the workflow works on the real validation sample `D:\篮球视频.mp4`.

## Non-Goals for V1

- Real-time camera ingestion or live recognition.
- Batch processing multiple videos in one run.
- Direct player-name recognition without prior enrollment.
- Cloud deployment or shared web access.
- Fully automatic cinematic highlight editing.

## Product Shape

The product is a desktop application with a local processing engine. The user experience is:

1. Import one long basketball video.
2. Start analysis.
3. Wait while the system detects made shots, extracts clips, and clusters clips by person.
4. Review grouped clips in the UI.
5. Rename groups if needed.
6. Export clips for a selected person or export all results.

This shape matches the user's constraints: large local video files, no cloud requirement, and a need to validate quality on a real sample video.

## Architecture

Use a two-layer architecture:

### 1. Desktop UI Layer

Responsibilities:

- Import a video file.
- Show task status and stage progress.
- Display generated clips and grouped results.
- Allow replay, rename, regroup, and export actions.
- Surface actionable errors when detection quality is poor.

Recommended stack:

- Electron + React for the desktop shell and interaction layer.

### 2. Local Video Analysis Engine

Responsibilities:

- Read and sample frames from the source video.
- Detect hoop/ball interactions and infer made-shot events.
- Extract clip files around each event.
- Track players and/or detect people in made-shot windows.
- Compute identity features and cluster clips belonging to the same person.
- Save metadata for later review and export.

Recommended stack:

- Python for orchestration and computer vision.
- OpenCV + FFmpeg for frame handling and clip extraction.
- YOLO-family models for hoop/ball/player detection.
- Face embedding plus person re-identification features for grouping.
- SQLite plus local file storage for job metadata and generated artifacts.

## Why This Architecture

The repository already contains a Python pipeline for shot detection, player tracking, jersey number recognition, and clip extraction. Keeping the video analysis engine in Python preserves that momentum and reduces rewrite risk. Adding a desktop UI on top creates a real product without forcing the core pipeline into a less suitable runtime.

Separating UI from analysis also keeps future changes contained. Detection and clustering models can improve independently of the desktop shell.

## Existing Repository Fit

The current repository already provides a CLI-oriented processing core:

- `src/pipeline.py` orchestrates shot detection, player tracking, identity assignment, clip extraction, and metadata generation.
- `src/detectors/shot_detector.py` handles made-shot detection.
- `src/detectors/player_detector.py` handles player tracking.
- `src/detectors/number_ocr.py` handles jersey-number OCR.
- `src/extractors/clip_extractor.py` handles clip cutting.

The desktop design should reuse this pipeline where possible, then evolve the identity stage from jersey-centric classification toward same-person clustering for the approved product scope.

## Core Processing Flow

### Step 1: Import and Inspect Video

The app reads the selected video's path, duration, frame rate, and resolution. It creates a dedicated analysis workspace for this run.

### Step 2: Detect Candidate Made Shots

The engine scans the video in two passes:

- A lower-frequency pass identifies stable court and hoop regions.
- A higher-frequency pass within candidate windows tracks the ball, hoop, and crossing motion to infer a made shot.

The intended V1 rule is automatic hoop-based made-shot detection, not manual confirmation and not scoreboard-based triggers.

### Step 3: Extract Shot Clips

For each detected made-shot timestamp, the engine cuts a short clip with configurable time before and after the event. It also produces preview thumbnails.

### Step 4: Group Clips by Same Person

For each made-shot clip, the engine extracts the most relevant person observations around the shot moment. It computes identity features and clusters clips that appear to belong to the same person.

The default output is anonymous grouping labels such as `Person A`, `Person B`, and `Person C`. The UI then lets the user rename those groups.

### Step 5: Review and Export

The user reviews grouped clips in the UI, replays them, optionally renames groups, and exports one group or all groups.

## Functional Modules

### Desktop Interface Module

Responsibilities:

- Video picker
- Job creation
- Progress and status display
- Results gallery grouped by person
- Export controls
- Lightweight correction actions such as rename and regroup

### Video Preprocessing Module

Responsibilities:

- Video metadata extraction
- Frame sampling and indexing
- Time-window preparation for downstream analysis

### Made-Shot Detection Module

Responsibilities:

- Hoop detection
- Ball detection
- Trajectory or crossing-event analysis
- Confidence scoring for each detected made shot

### Clip Extraction Module

Responsibilities:

- Clip cutting around target timestamps
- Thumbnail generation
- Output naming and directory organization

### Person Identity Grouping Module

Responsibilities:

- Face crop and/or body crop extraction
- Embedding computation
- Same-person clustering across clips
- Confidence or quality scoring on clusters

### Results and Metadata Module

Responsibilities:

- Store source-video metadata
- Store detected events and grouped outputs
- Persist user renaming and manual correction actions
- Support re-open of a completed analysis run

## Data Model Expectations

At minimum, one completed job should persist:

- Source video path
- Video metadata (duration, fps, resolution)
- Detected made-shot events with timestamps and confidence
- Generated clip file paths
- Person-cluster IDs and their member clips
- Optional preview thumbnails
- User-edited display names for each cluster

## Output Expectations

V1 should generate a results structure equivalent to:

```text
analysis_runs/{video_name}/
├── metadata.json
├── thumbnails/
├── clips/
│   ├── shot_001.mp4
│   ├── shot_002.mp4
│   └── ...
└── grouped/
    ├── person_a/
    ├── person_b/
    └── unknown/
```

The exact storage layout may evolve, but the product must preserve both raw clip outputs and grouped outputs.

## Error Handling

The app must fail clearly and recover predictably in these scenarios:

### Video Cannot Be Read

- Show that the file is unsupported, missing, or corrupted.
- Do not silently fail.

### Hoop Not Reliably Detected

- Explain that the current video angle or visibility is not compatible with the model.
- Preserve partial logs and diagnostics.

### Zero Made Shots Detected

- Complete the run with an empty result set.
- Explain that no made shots were found rather than implying the app crashed.

### Person Grouping Is Unstable

- Allow the user to rename groups.
- Reserve a fallback `unknown` or low-confidence bucket.

### Processing Is Slow

- Expose stage-by-stage progress so the app feels busy rather than frozen.
- Identify the current phase, such as detection, extraction, or grouping.

## Quality Trade-Offs and Scope Decisions

Several choices were deliberately narrowed for V1:

- Same-person clustering is chosen over direct player-name recognition because it is much more realistic without an enrollment dataset.
- Single-video processing is chosen over multi-video or live pipelines to keep the first release reliable.
- Automatic hoop-based detection is kept because the user explicitly requested automatic recognition, but the design accepts that accuracy may vary by angle, lighting, and occlusion.

This means V1 is evaluated by being usable and testable on real footage, not by universal accuracy across every court setup.

## Testing Strategy

### Unit Tests

Cover:

- Video metadata loading
- Timestamp-to-clip cutting logic
- Results grouping and export logic
- Metadata serialization

### Integration Tests

Cover:

- End-to-end processing from input video to output clips
- Data handoff between shot detection, extraction, and grouping
- Failure-path behavior for unreadable videos and empty results

### Real Sample Validation

The real acceptance sample is:

- `D:\篮球视频.mp4`

The system must be validated against that specific sample as part of V1 readiness. This is not optional, because the user already has a real target video and explicitly wants validation against it.

## Acceptance Criteria

V1 is acceptable when all of the following are true:

- A user can import one long basketball video and start a local analysis run.
- The app completes without crashing on the target sample workflow.
- The engine outputs a set of playable made-shot clips.
- Each clip roughly covers the made-shot moment with usable context before and after the shot.
- The app groups clips into same-person clusters.
- The UI displays grouped clips and supports replay.
- The user can rename a detected group.
- The user can export clips for one group or all groups.
- The workflow runs successfully at least once on `D:\篮球视频.mp4` and produces inspectable output.

## Explicit Exclusions From This Design

This design does not commit to:

- Guaranteed direct identification of real-world player names
- Universal accuracy across all camera placements
- Real-time inference constraints
- Multi-user collaboration or online sync

## Next Step

After this design is approved and written, the implementation plan should focus on evolving the current CLI-first repository into a desktop product while preserving the proven Python processing core.
