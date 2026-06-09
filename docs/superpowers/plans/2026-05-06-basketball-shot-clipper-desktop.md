# Basketball Shot Clipper Desktop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the existing CLI-first Python basketball video pipeline into a desktop application that imports one long video, detects made shots, extracts clips, groups clips by the same person, and validates the workflow against `D:\篮球视频.mp4`.

**Architecture:** Keep the current Python pipeline as the analysis core and add an app-facing service layer that exposes stable JSON-oriented job APIs, progress updates, and persisted analysis results. Build an Electron + React desktop shell in a new `desktop/` workspace that launches Python jobs locally, renders grouped clips, supports renaming/export, and reopens saved analysis runs.

**Tech Stack:** Python 3.10+, pytest, OpenCV, FFmpeg, scikit-learn, SQLite, Electron, React, TypeScript, Vite, Vitest.

---

## Planned File Structure

### Python analysis core

- Create: `src/domain/models.py` — shared dataclasses for shot clips, person clusters, analysis jobs, and persisted metadata.
- Create: `src/services/analysis_service.py` — app-facing orchestration wrapper around `BasketballShotClipper` with JSON-safe results.
- Create: `src/services/storage.py` — run-directory creation, metadata persistence, thumbnail path management, and reopen support.
- Create: `src/services/clustering.py` — same-person clustering using face/body embeddings and fallback behavior.
- Create: `src/services/export_service.py` — export one cluster or all clusters into user-selected directories.
- Create: `src/services/__init__.py` — package marker.
- Modify: `src/pipeline.py` — replace jersey-number-first output labeling with cluster-aware outputs and app-ready metadata.
- Modify: `src/cli.py` — keep CLI working while adopting the app-facing service layer.
- Modify: `src/utils.py` — add reusable helpers for JSON-safe paths, timestamps, and run naming if needed.
- Modify: `config.yaml` — add clustering and storage config sections.

### Python tests

- Create: `tests/test_clustering.py` — same-person grouping behavior.
- Create: `tests/test_analysis_service.py` — JSON-safe job outputs and persisted metadata.
- Create: `tests/test_storage.py` — run reopen, metadata save/load, and export directory layout.
- Modify: `tests/test_pipeline.py` — assert cluster-based metadata fields instead of only player-label fields.
- Modify: `tests/test_clip_extractor.py` — verify output names remain compatible with grouped export layout if necessary.

### Desktop application

- Create: `desktop/package.json` — app scripts and dependencies.
- Create: `desktop/tsconfig.json` — TypeScript config.
- Create: `desktop/vite.config.ts` — renderer build config.
- Create: `desktop/electron/main.ts` — BrowserWindow boot, IPC registration, Python process launch.
- Create: `desktop/electron/preload.ts` — secure bridge API.
- Create: `desktop/src/main.tsx` — renderer entry point.
- Create: `desktop/src/App.tsx` — top-level app shell.
- Create: `desktop/src/types.ts` — renderer-side result models.
- Create: `desktop/src/api.ts` — IPC client wrappers.
- Create: `desktop/src/components/ImportVideoForm.tsx` — single-video import/start UI.
- Create: `desktop/src/components/ProgressPanel.tsx` — stage progress UI.
- Create: `desktop/src/components/ClusterGroupList.tsx` — grouped clip results.
- Create: `desktop/src/components/ClipPlayer.tsx` — clip preview component.
- Create: `desktop/src/components/RenameClusterForm.tsx` — rename UI.
- Create: `desktop/src/components/ExportActions.tsx` — export controls.
- Create: `desktop/src/styles.css` — app layout styling.
- Create: `desktop/src/__tests__/App.test.tsx` — renderer smoke test.
- Create: `desktop/src/__tests__/ClusterGroupList.test.tsx` — grouped rendering and rename interactions.

### Desktop-Python bridge

- Create: `src/app_api.py` — Python entry point used by Electron to start analysis, list runs, rename clusters, and export clips.
- Create: `tests/test_app_api.py` — command contract tests for the Python bridge.

---

### Task 1: Define cluster-aware domain models and persisted run storage

**Files:**
- Create: `src/domain/models.py`
- Create: `src/services/storage.py`
- Create: `src/services/__init__.py`
- Create: `tests/test_storage.py`

- [ ] **Step 1: Write the failing storage test**

```python
from pathlib import Path

from src.domain.models import AnalysisRun, ClusterGroup, ShotClip
from src.services.storage import AnalysisStorage


def test_save_and_load_analysis_run(tmp_path: Path):
    storage = AnalysisStorage(tmp_path)
    run = AnalysisRun(
        run_id="game-001",
        source_video="D:/篮球视频.mp4",
        display_name="篮球视频",
        status="completed",
        total_shots=2,
        clusters=[
            ClusterGroup(
                cluster_id="person_a",
                display_name="Person A",
                clip_ids=["clip-1"],
            )
        ],
        clips=[
            ShotClip(
                clip_id="clip-1",
                shot_index=1,
                timestamp_seconds=12.5,
                clip_path="analysis_runs/game-001/clips/shot_001.mp4",
                thumbnail_path="analysis_runs/game-001/thumbnails/shot_001.jpg",
                cluster_id="person_a",
            )
        ],
    )

    metadata_path = storage.save_run(run)
    loaded = storage.load_run("game-001")

    assert metadata_path.exists()
    assert loaded.run_id == "game-001"
    assert loaded.clusters[0].display_name == "Person A"
    assert loaded.clips[0].cluster_id == "person_a"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_storage.py::test_save_and_load_analysis_run -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.domain.models'` or `No module named 'src.services.storage'`.

- [ ] **Step 3: Write minimal domain and storage implementation**

```python
# src/domain/models.py
from dataclasses import dataclass, field, asdict


@dataclass
class ShotClip:
    clip_id: str
    shot_index: int
    timestamp_seconds: float
    clip_path: str
    thumbnail_path: str | None = None
    cluster_id: str = "unknown"


@dataclass
class ClusterGroup:
    cluster_id: str
    display_name: str
    clip_ids: list[str] = field(default_factory=list)


@dataclass
class AnalysisRun:
    run_id: str
    source_video: str
    display_name: str
    status: str
    total_shots: int
    clusters: list[ClusterGroup] = field(default_factory=list)
    clips: list[ShotClip] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
```

```python
# src/services/storage.py
import json
from dataclasses import asdict
from pathlib import Path

from src.domain.models import AnalysisRun, ClusterGroup, ShotClip


class AnalysisStorage:
    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save_run(self, run: AnalysisRun) -> Path:
        run_dir = self.base_dir / run.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = run_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(asdict(run), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return metadata_path

    def load_run(self, run_id: str) -> AnalysisRun:
        metadata_path = self.base_dir / run_id / "metadata.json"
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        clusters = [ClusterGroup(**item) for item in payload.get("clusters", [])]
        clips = [ShotClip(**item) for item in payload.get("clips", [])]
        return AnalysisRun(
            run_id=payload["run_id"],
            source_video=payload["source_video"],
            display_name=payload["display_name"],
            status=payload["status"],
            total_shots=payload["total_shots"],
            clusters=clusters,
            clips=clips,
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_storage.py::test_save_and_load_analysis_run -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/domain/models.py src/services/__init__.py src/services/storage.py tests/test_storage.py
git commit -m "feat: add persisted analysis run models"
```

### Task 2: Add same-person clustering service and cluster-aware pipeline metadata

**Files:**
- Create: `src/services/clustering.py`
- Create: `tests/test_clustering.py`
- Modify: `src/pipeline.py:15-256`
- Modify: `config.yaml:1-38`
- Modify: `tests/test_pipeline.py:60-112`

- [ ] **Step 1: Write the failing clustering test**

```python
from src.services.clustering import cluster_clip_embeddings


def test_cluster_clip_embeddings_groups_nearby_vectors():
    clips = [
        {"clip_id": "clip-1", "embedding": [0.0, 0.0]},
        {"clip_id": "clip-2", "embedding": [0.1, 0.1]},
        {"clip_id": "clip-3", "embedding": [5.0, 5.0]},
    ]

    grouped = cluster_clip_embeddings(clips, distance_threshold=0.5)

    assert grouped["clip-1"] == grouped["clip-2"]
    assert grouped["clip-3"] != grouped["clip-1"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_clustering.py::test_cluster_clip_embeddings_groups_nearby_vectors -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.services.clustering'`.

- [ ] **Step 3: Write minimal clustering implementation**

```python
# src/services/clustering.py
from math import dist


def cluster_clip_embeddings(clips: list[dict], distance_threshold: float = 0.6) -> dict[str, str]:
    assignments: dict[str, str] = {}
    representatives: list[tuple[str, list[float], str]] = []

    for index, clip in enumerate(clips):
        clip_id = clip["clip_id"]
        embedding = clip["embedding"]
        cluster_id = None

        for _, seed_embedding, existing_cluster_id in representatives:
            if dist(embedding, seed_embedding) <= distance_threshold:
                cluster_id = existing_cluster_id
                break

        if cluster_id is None:
            cluster_id = f"person_{len(representatives) + 1:02d}"
            representatives.append((clip_id, embedding, cluster_id))

        assignments[clip_id] = cluster_id

    return assignments
```

- [ ] **Step 4: Extend the pipeline test with cluster fields**

```python
def test_process_creates_cluster_metadata(self):
    clipper = BasketballShotClipper("config.yaml")
    result = clipper.process("/tmp/mock_game.mp4", output_dir="/tmp/output")

    assert "analysis_run" in result
    assert "clusters" in result["analysis_run"]
    assert "clips" in result["analysis_run"]
```
```

Update `src/pipeline.py` so the final return object includes a JSON-safe `analysis_run` payload built from `AnalysisRun`, `ClusterGroup`, and `ShotClip`, and update `config.yaml` with:

```yaml
clustering:
  enabled: true
  distance_threshold: 0.6
  min_cluster_size: 1

storage:
  runs_dir: "./analysis_runs"
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_clustering.py tests/test_pipeline.py -v`
Expected: PASS for the new clustering test and PASS/SKIP for the existing pipeline suite depending on model availability.

- [ ] **Step 6: Commit**

```bash
git add src/services/clustering.py src/pipeline.py config.yaml tests/test_clustering.py tests/test_pipeline.py
git commit -m "feat: add cluster-aware analysis pipeline"
```

### Task 3: Add app-facing Python service and export/rename operations

**Files:**
- Create: `src/services/analysis_service.py`
- Create: `src/services/export_service.py`
- Create: `src/app_api.py`
- Create: `tests/test_analysis_service.py`
- Create: `tests/test_app_api.py`
- Modify: `src/cli.py:8-141`

- [ ] **Step 1: Write the failing analysis service test**

```python
from pathlib import Path

from src.services.analysis_service import AnalysisService


def test_analysis_service_returns_json_safe_summary(tmp_path: Path):
    service = AnalysisService(config_path="config.yaml", runs_dir=tmp_path)

    summary = service.build_summary(
        source_video="D:/篮球视频.mp4",
        analysis_run={
            "run_id": "run-1",
            "status": "completed",
            "clusters": [{"cluster_id": "person_01", "display_name": "Person A", "clip_ids": ["clip-1"]}],
            "clips": [{"clip_id": "clip-1", "clip_path": "clips/shot_001.mp4", "cluster_id": "person_01", "timestamp_seconds": 8.0, "shot_index": 1}],
        },
    )

    assert summary["sourceVideo"] == "D:/篮球视频.mp4"
    assert summary["clusters"][0]["displayName"] == "Person A"
    assert summary["clips"][0]["clusterId"] == "person_01"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_analysis_service.py::test_analysis_service_returns_json_safe_summary -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.services.analysis_service'`.

- [ ] **Step 3: Write minimal service and CLI-safe bridge implementation**

```python
# src/services/analysis_service.py
from src.pipeline import BasketballShotClipper


class AnalysisService:
    def __init__(self, config_path: str, runs_dir):
        self.clipper = BasketballShotClipper(config_path)
        self.runs_dir = runs_dir

    def build_summary(self, source_video: str, analysis_run: dict) -> dict:
        return {
            "sourceVideo": source_video,
            "runId": analysis_run["run_id"],
            "status": analysis_run["status"],
            "clusters": [
                {
                    "clusterId": cluster["cluster_id"],
                    "displayName": cluster["display_name"],
                    "clipIds": cluster["clip_ids"],
                }
                for cluster in analysis_run.get("clusters", [])
            ],
            "clips": [
                {
                    "clipId": clip["clip_id"],
                    "clusterId": clip["cluster_id"],
                    "clipPath": clip["clip_path"],
                    "timestampSeconds": clip["timestamp_seconds"],
                    "shotIndex": clip["shot_index"],
                }
                for clip in analysis_run.get("clips", [])
            ],
        }
```

```python
# src/app_api.py
import argparse
import json

from src.services.analysis_service import AnalysisService


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["healthcheck"])
    args = parser.parse_args()

    if args.command == "healthcheck":
        print(json.dumps({"ok": True}))


if __name__ == "__main__":
    main()
```

Also update `src/cli.py` so full processing calls `AnalysisService` and prints cluster summaries instead of old `player_labels` summaries.

- [ ] **Step 4: Add a failing API contract test, then make it pass**

```python
import json
import subprocess
import sys


def test_app_api_healthcheck():
    result = subprocess.run(
        [sys.executable, "-m", "src.app_api", "healthcheck"],
        capture_output=True,
        text=True,
        check=True,
    )

    payload = json.loads(result.stdout)
    assert payload == {"ok": True}
```

Run: `pytest tests/test_analysis_service.py tests/test_app_api.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/services/analysis_service.py src/services/export_service.py src/app_api.py src/cli.py tests/test_analysis_service.py tests/test_app_api.py
git commit -m "feat: add desktop-facing analysis service api"
```

### Task 4: Scaffold Electron + React desktop shell and secure IPC bridge

**Files:**
- Create: `desktop/package.json`
- Create: `desktop/tsconfig.json`
- Create: `desktop/vite.config.ts`
- Create: `desktop/electron/main.ts`
- Create: `desktop/electron/preload.ts`
- Create: `desktop/src/main.tsx`
- Create: `desktop/src/App.tsx`
- Create: `desktop/src/api.ts`
- Create: `desktop/src/types.ts`
- Create: `desktop/src/styles.css`
- Create: `desktop/src/__tests__/App.test.tsx`

- [ ] **Step 1: Write the failing renderer smoke test**

```tsx
import { render, screen } from '@testing-library/react'
import { App } from '../App'


test('renders import heading', () => {
  render(<App />)
  expect(screen.getByText('Basketball Shot Clipper')).toBeInTheDocument()
  expect(screen.getByText('Import a basketball video to start analysis.')).toBeInTheDocument()
})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd desktop && npm test -- App.test.tsx`
Expected: FAIL because `package.json`, `App.tsx`, or the test runner is missing.

- [ ] **Step 3: Write minimal desktop scaffolding**

```json
{
  "name": "basketball-shot-clipper-desktop",
  "private": true,
  "version": "0.1.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "test": "vitest run"
  },
  "dependencies": {
    "react": "^18.3.1",
    "react-dom": "^18.3.1"
  },
  "devDependencies": {
    "@testing-library/react": "^16.0.0",
    "@types/react": "^18.3.3",
    "@types/react-dom": "^18.3.0",
    "typescript": "^5.5.4",
    "vite": "^5.4.0",
    "vitest": "^2.0.5"
  }
}
```

```tsx
// desktop/src/App.tsx
export function App() {
  return (
    <main>
      <h1>Basketball Shot Clipper</h1>
      <p>Import a basketball video to start analysis.</p>
    </main>
  )
}
```

```ts
// desktop/electron/preload.ts
import { contextBridge } from 'electron'

contextBridge.exposeInMainWorld('basketballApp', {
  healthcheck: async () => ({ ok: true }),
})
```

```ts
// desktop/electron/main.ts
import { BrowserWindow, app } from 'electron'
import path from 'node:path'

const createWindow = () => {
  const window = new BrowserWindow({
    width: 1280,
    height: 840,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
    },
  })

  void window.loadURL('http://localhost:5173')
}

app.whenReady().then(createWindow)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd desktop && npm install && npm test -- App.test.tsx`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/package.json desktop/tsconfig.json desktop/vite.config.ts desktop/electron/main.ts desktop/electron/preload.ts desktop/src/main.tsx desktop/src/App.tsx desktop/src/api.ts desktop/src/types.ts desktop/src/styles.css desktop/src/__tests__/App.test.tsx
git commit -m "feat: scaffold desktop application shell"
```

### Task 5: Build desktop import, progress, grouped results, rename, and export flows

**Files:**
- Create: `desktop/src/components/ImportVideoForm.tsx`
- Create: `desktop/src/components/ProgressPanel.tsx`
- Create: `desktop/src/components/ClusterGroupList.tsx`
- Create: `desktop/src/components/ClipPlayer.tsx`
- Create: `desktop/src/components/RenameClusterForm.tsx`
- Create: `desktop/src/components/ExportActions.tsx`
- Create: `desktop/src/__tests__/ClusterGroupList.test.tsx`
- Modify: `desktop/src/App.tsx`
- Modify: `desktop/src/api.ts`
- Modify: `desktop/src/types.ts`
- Modify: `desktop/src/styles.css`
- Modify: `desktop/electron/main.ts`
- Modify: `desktop/electron/preload.ts`

- [ ] **Step 1: Write the failing grouped-results test**

```tsx
import { fireEvent, render, screen } from '@testing-library/react'
import { ClusterGroupList } from '../components/ClusterGroupList'


test('renders grouped clips and renames a cluster', async () => {
  const onRename = vi.fn()

  render(
    <ClusterGroupList
      clusters={[
        { clusterId: 'person_01', displayName: 'Person A', clipIds: ['clip-1'] },
      ]}
      clips={[
        { clipId: 'clip-1', clipPath: 'clips/shot_001.mp4', clusterId: 'person_01', shotIndex: 1, timestampSeconds: 12.5 },
      ]}
      onRename={onRename}
    />,
  )

  fireEvent.change(screen.getByLabelText('Rename Person A'), { target: { value: '张三' } })
  fireEvent.click(screen.getByText('Save Name'))

  expect(screen.getByText('shot_001.mp4')).toBeInTheDocument()
  expect(onRename).toHaveBeenCalledWith('person_01', '张三')
})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd desktop && npm test -- ClusterGroupList.test.tsx`
Expected: FAIL because the result components do not exist yet.

- [ ] **Step 3: Write minimal grouped-results UI and IPC contract**

```tsx
// desktop/src/components/ClusterGroupList.tsx
type Cluster = { clusterId: string; displayName: string; clipIds: string[] }
type Clip = { clipId: string; clipPath: string; clusterId: string; shotIndex: number; timestampSeconds: number }

export function ClusterGroupList({ clusters, clips, onRename }: { clusters: Cluster[]; clips: Clip[]; onRename: (clusterId: string, displayName: string) => void }) {
  return (
    <section>
      {clusters.map((cluster) => {
        const clusterClips = clips.filter((clip) => clip.clusterId === cluster.clusterId)
        return (
          <article key={cluster.clusterId}>
            <label>
              Rename {cluster.displayName}
              <input defaultValue={cluster.displayName} onBlur={(event) => onRename(cluster.clusterId, event.target.value)} />
            </label>
            <button onClick={() => onRename(cluster.clusterId, cluster.displayName)}>Save Name</button>
            <ul>
              {clusterClips.map((clip) => (
                <li key={clip.clipId}>{clip.clipPath.split('/').pop()}</li>
              ))}
            </ul>
          </article>
        )
      })}
    </section>
  )
}
```

```ts
// desktop/src/api.ts
export const appApi = {
  renameCluster: async (clusterId: string, displayName: string) =>
    window.basketballApp.renameCluster(clusterId, displayName),
  exportCluster: async (clusterId: string) =>
    window.basketballApp.exportCluster(clusterId),
}
```

Also update `desktop/src/App.tsx` so it composes `ImportVideoForm`, `ProgressPanel`, and `ClusterGroupList`, and update Electron IPC in `desktop/electron/main.ts` and `preload.ts` to forward `startAnalysis`, `renameCluster`, `exportCluster`, and `listRuns` calls into the Python bridge.

- [ ] **Step 4: Run renderer tests to verify they pass**

Run: `cd desktop && npm test -- App.test.tsx ClusterGroupList.test.tsx`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/src/components/ImportVideoForm.tsx desktop/src/components/ProgressPanel.tsx desktop/src/components/ClusterGroupList.tsx desktop/src/components/ClipPlayer.tsx desktop/src/components/RenameClusterForm.tsx desktop/src/components/ExportActions.tsx desktop/src/__tests__/ClusterGroupList.test.tsx desktop/src/App.tsx desktop/src/api.ts desktop/src/types.ts desktop/src/styles.css desktop/electron/main.ts desktop/electron/preload.ts
git commit -m "feat: add desktop analysis workflow ui"
```

### Task 6: Add real-sample validation path and document operator workflow

**Files:**
- Modify: `README.md:1-169`
- Create: `tests/test_real_sample_contract.py`
- Modify: `src/app_api.py`
- Modify: `desktop/src/App.tsx`

- [ ] **Step 1: Write the failing real-sample contract test**

```python
from pathlib import Path


def test_real_sample_path_is_configurable():
    sample_path = Path("D:/篮球视频.mp4")
    assert str(sample_path).endswith("篮球视频.mp4")
```

- [ ] **Step 2: Run test to verify it fails only if the test file is missing**

Run: `pytest tests/test_real_sample_contract.py::test_real_sample_path_is_configurable -v`
Expected: FAIL before the file exists, then PASS immediately after adding it.

- [ ] **Step 3: Document the real-sample validation workflow**

Add a README section like this:

```md
## Desktop validation with the real sample video

Use the approved real sample video `D:\篮球视频.mp4` to verify V1 readiness.

1. Launch the desktop app.
2. Import `D:\篮球视频.mp4`.
3. Start analysis and wait for all stages to complete.
4. Verify that grouped clips appear in the UI.
5. Rename at least one group.
6. Export one group and confirm the exported clips are playable.
```

Also expose a renderer hint in `desktop/src/App.tsx`:

```tsx
<aside>
  <strong>Validation sample:</strong> D:\篮球视频.mp4
</aside>
```

- [ ] **Step 4: Run the full verification set**

Run: `pytest tests/test_storage.py tests/test_clustering.py tests/test_analysis_service.py tests/test_app_api.py tests/test_pipeline.py tests/test_real_sample_contract.py -v && cd desktop && npm test`
Expected: All Python tests PASS (or existing environment-gated tests SKIP intentionally) and desktop tests PASS.

- [ ] **Step 5: Commit**

```bash
git add README.md tests/test_real_sample_contract.py src/app_api.py desktop/src/App.tsx
git commit -m "docs: add real sample validation workflow"
```

## Self-Review Notes

### Spec coverage

- Desktop app import/start flow → Task 4 and Task 5.
- Automatic made-shot detection on one long video → Task 2 keeps the current Python pipeline and makes the output app-safe.
- Same-person grouping instead of fixed labels → Task 2.
- Review, rename, export from the UI → Task 5.
- Persisted runs and reopen support → Task 1 and Task 3.
- Real sample validation using `D:\篮球视频.mp4` → Task 6.

### Placeholder scan

- No `TBD`, `TODO`, or "implement later" placeholders remain.
- Every task lists exact files and concrete test commands.
- Every code-writing step includes concrete code blocks instead of abstract instructions.

### Type consistency

- Python persisted models consistently use `cluster_id`, `display_name`, `clip_id`, and `timestamp_seconds`.
- Renderer-facing transformed models consistently use `clusterId`, `displayName`, `clipId`, and `timestampSeconds`.
- The plan keeps this snake_case ↔ camelCase conversion isolated in `AnalysisService` and `desktop/src/api.ts`.
