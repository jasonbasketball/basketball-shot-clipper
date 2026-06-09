# Windows One-Click Installer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a Windows-installable Basketball Shot Clipper app that lets the user choose a source video path and output directory, then start clipping with one click.

**Architecture:** Keep Python as the validated video-analysis core and extend the Electron shell so it can select paths, start runs, show completion actions, and work in both development and packaged modes. Add packaging configuration so the app can be built into a Windows installer from a standard desktop build flow.

**Tech Stack:** Python 3.10+, Electron, React, TypeScript, Vite, Electron Builder, pytest, Vitest, FFmpeg.

---

## Planned File Structure

- Modify: `src/domain/models.py` — persist output directory and concatenated video path with each run.
- Modify: `src/services/storage.py` — load the new persisted fields.
- Modify: `src/services/analysis_service.py` — surface output directory and concatenated video path in JSON-safe summaries.
- Modify: `src/app_api.py` — keep start-analysis contract aligned with output-directory support.
- Modify: `desktop/electron/main.ts` — add choose-video, choose-output, open-path, and production resource/file loading.
- Modify: `desktop/electron/preload.ts` — expose the new IPC methods safely.
- Modify: `desktop/src/types.ts` — add output directory and concatenated video path fields plus new bridge methods.
- Modify: `desktop/src/api.ts` — expose the expanded desktop API.
- Modify: `desktop/src/App.tsx` — add one-click workflow for choosing source/output paths and opening results.
- Modify: `desktop/src/components/ImportVideoForm.tsx` — render source and output path controls.
- Modify: `desktop/src/components/ProgressPanel.tsx` — render output and completion metadata.
- Modify: `desktop/src/styles.css` — support the expanded form and action layout.
- Modify: `desktop/src/__tests__/App.test.tsx` — verify source/output controls render.
- Modify: `desktop/package.json` — add build/package scripts and Electron Builder config.
- Create: `desktop/tsconfig.electron.json` — emit Electron main/preload bundles.
- Create: `desktop/backend/entry.py` — backend wrapper entrypoint for Windows packaging.
- Modify: `README.md` — document one-click desktop flow and packaging/build commands.

## Task 1: Persist desktop-result metadata

**Files:**
- Modify: `src/domain/models.py`
- Modify: `src/services/storage.py`
- Modify: `src/services/analysis_service.py`
- Test: `tests/test_storage.py`
- Test: `tests/test_analysis_service.py`

- [ ] Add optional `output_dir` and `concatenated_video_path` fields to `AnalysisRun`.
- [ ] Update storage load/save round-trip to preserve those fields.
- [ ] Extend the JSON-safe desktop summary to include `outputDirectory` and `concatenatedVideoPath`.
- [ ] Run the affected Python tests and keep them green.

## Task 2: Expand the desktop bridge

**Files:**
- Modify: `desktop/electron/main.ts`
- Modify: `desktop/electron/preload.ts`
- Modify: `desktop/src/types.ts`
- Modify: `desktop/src/api.ts`

- [ ] Add native file-picker support for choosing a source video file.
- [ ] Reuse directory selection for choosing the output folder.
- [ ] Add an `openPath` bridge method so the renderer can open folders/files.
- [ ] Make `startAnalysis` accept both `videoPath` and `outputDir`.
- [ ] Keep the Python command contract and structured error handling intact.

## Task 3: Build the one-click renderer flow

**Files:**
- Modify: `desktop/src/App.tsx`
- Modify: `desktop/src/components/ImportVideoForm.tsx`
- Modify: `desktop/src/components/ProgressPanel.tsx`
- Modify: `desktop/src/styles.css`
- Test: `desktop/src/__tests__/App.test.tsx`

- [ ] Add visible controls for source video path and output directory.
- [ ] Add “Choose video” and “Choose output folder” buttons.
- [ ] Disable the start button until both fields are populated.
- [ ] Show output directory and concatenated review video after completion.
- [ ] Add “Open output directory” and “Open review video” actions.
- [ ] Update tests to prove these controls render.

## Task 4: Support production Electron builds and Windows packaging

**Files:**
- Modify: `desktop/package.json`
- Create: `desktop/tsconfig.electron.json`
- Modify: `desktop/electron/main.ts`
- Create: `desktop/backend/entry.py`

- [ ] Add separate renderer/electron build scripts.
- [ ] Add Electron Builder configuration targeting Windows NSIS installer output.
- [ ] Make the Electron main process load `http://localhost:5173` in development and local built files in production.
- [ ] Add backend resource path lookup that works in packaged mode.
- [ ] Add a packaging-ready Python backend entrypoint for future bundling.

## Task 5: Verify and document the flow

**Files:**
- Modify: `README.md`

- [ ] Run desktop tests.
- [ ] Run the desktop renderer build.
- [ ] Run the Electron TypeScript build.
- [ ] Document how to build the Windows installer and what remains environment-dependent.
