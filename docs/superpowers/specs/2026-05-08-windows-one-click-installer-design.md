# Basketball Shot Clipper Windows One-Click Installer Design

## Summary

Turn the current basketball-shot-clipper into a Windows-installable desktop application. The user should be able to install the app with a standard Windows installer, choose a source video path and an output directory, click one button, and receive filtered made-shot clips, a concatenated review video, and metadata without touching the command line.

## Approved Goals

- Ship a Windows-friendly desktop app with a normal installation flow.
- Let the user choose the input video path.
- Let the user choose the output directory.
- Keep the current validated shot-selection standard:
  - only the nearest hoop
  - 3 seconds before + 3 seconds after the made basket
  - single-clip outputs + concatenated `all_made_shots.mp4`
- Keep the existing Python video-analysis core and wrap it with a polished Electron shell.

## Non-Goals

- Cloud processing
- Multi-video batch queues in V1
- Live camera ingestion
- Rewriting the Python CV pipeline into JavaScript
- Complex editing workflows beyond one-click processing and result review

## Product Shape

The product becomes a desktop app with a very small number of controls:

1. Source video path
2. Output directory path
3. Start button
4. Result actions: open output directory, open concatenated video, export grouped clips

The ideal happy path is:

1. Install the app from `setup.exe`
2. Launch from the desktop icon
3. Pick a source video
4. Pick an output folder
5. Click “Start clipping”
6. Wait for local processing to finish
7. Open the generated folder and review `all_made_shots.mp4`

## Architecture

### Desktop Shell

Use Electron + React as the Windows-facing shell. The renderer owns the form state, validation messaging, and review UI. The Electron main process owns native dialogs, filesystem-opening actions, and backend process orchestration.

### Processing Core

Keep the Python pipeline as the analysis engine. It already contains the validated detection rules, clip extraction, grouping, and concatenation behavior. The desktop shell should treat Python as a local worker with a stable JSON command contract.

### Packaging Strategy

The Windows build should package:

- the Electron renderer bundle
- the Electron main/preload bundles
- the Python backend entrypoint or packaged backend executable
- config and model files required at runtime

In development mode, Electron may continue to call `python -m src.app_api` from the repo root. In packaged mode, Electron must look up bundled runtime resources instead of assuming the source repository exists.

## UX Design

### Main Form

Required fields:

- Source video path text input
- “Choose video” button
- Output directory text input
- “Choose output folder” button

Primary action:

- “Start clipping” button, disabled until both paths are present

### Progress and Completion

Show:

- current stage text
- run status
- count of detected shots when complete
- selected output directory
- concatenated review video path when available

### Completion Actions

Show buttons for:

- Open output directory
- Open concatenated video

These should call native shell actions through Electron instead of exposing raw Node APIs to the renderer.

## Data Contract Changes

The desktop summary payload should expose enough information for one-click review:

- source video path
- output directory
- concatenated video path
- grouped clips
- clip paths
- total shot count

This summary must remain JSON-safe and stable across Python and Electron boundaries.

## Packaging Design

### Development Mode

- Renderer loads from Vite dev server
- Electron calls Python from the repo root

### Production Mode

- Renderer loads from local built `dist/index.html`
- Electron resolves backend resources from packaged paths
- Windows installer is created through Electron Builder

### Installer Target

Primary target: Windows installer (`setup.exe`)

Optional later target: portable build

## Risks and Mitigations

### Risk: Production Electron cannot find Python/backend resources

Mitigation:

- isolate resource path resolution in Electron main process
- support separate dev and packaged backend lookup logic
- include explicit packaging config for backend resources

### Risk: User confusion around output location

Mitigation:

- make output path explicit in the form
- surface output path in completion summary
- provide “Open output directory” action

### Risk: Packaging a Windows installer from a non-Windows environment may not be fully verifiable here

Mitigation:

- fully implement and verify the build configuration and desktop app flow in this repo
- verify local renderer/electron build outputs
- keep Windows packaging configuration explicit and scriptable

## Acceptance Criteria

This work is complete when all of the following are true:

- The desktop app supports choosing a source video path.
- The desktop app supports choosing an output directory.
- The desktop app starts analysis with a single button click.
- The completion state exposes output-folder and concatenated-video actions.
- Production Electron can load the built renderer instead of assuming a dev server.
- The repo includes Windows installer packaging configuration.
- Existing desktop and pipeline tests still pass after the changes.
