import { useEffect, useState, type Dispatch, type SetStateAction } from 'react'
import { appApi } from './api'
import { CalibrationDialog } from './components/CalibrationDialog'
import { ClusterGroupList } from './components/ClusterGroupList'
import { ImportVideoForm } from './components/ImportVideoForm'
import { ProgressPanel } from './components/ProgressPanel'
import type { AnalysisSummary, Sensitivity } from './types'


const initialSummary: AnalysisSummary = {
  sourceVideo: '',
  runId: '',
  status: 'idle',
  totalShots: 0,
  outputDirectory: null,
  concatenatedVideoPath: null,
  clusters: [],
  clips: [],
}


type CalibrationState = {
  open: boolean
  previewImage: string | null
  autoSuggestion: number[] | null
  pendingVideoPath: string
  warning: string | null
}


function usePersistedState<T extends string>(key: string, fallback: T): [T, Dispatch<SetStateAction<T>>] {
  const [value, setValue] = useState<T>(() => {
    try {
      const stored = window.localStorage.getItem(key)
      return (stored as T) ?? fallback
    } catch {
      return fallback
    }
  })
  useEffect(() => {
    try {
      window.localStorage.setItem(key, value)
    } catch {
      // ignore (quota / private mode)
    }
  }, [key, value])
  return [value, setValue]
}


export function App() {
  const [videoPath, setVideoPath] = usePersistedState<string>('bsc.videoV23', '')
  const [outputDir, setOutputDir] = usePersistedState<string>('bsc.outputV23', 'D:\\篮球剪辑\\02_剪辑成片')
  const [sensitivity, setSensitivity] = usePersistedState<Sensitivity>('bsc.sensitivity', 'balanced')
  const [stage, setStage] = useState('准备启动')
  const [status, setStatus] = useState('idle')
  const [progressPercent, setProgressPercent] = useState(0)
  const [summary, setSummary] = useState<AnalysisSummary>(initialSummary)
  const [history, setHistory] = useState<AnalysisSummary[]>([])
  const [calibration, setCalibration] = useState<CalibrationState>({
    open: false,
    previewImage: null,
    autoSuggestion: null,
    pendingVideoPath: '',
    warning: null
  })
  const isRunning = status === 'running' || status === 'preparing'
  const restore = (run: AnalysisSummary) => {
    setSummary(run)
    setProgressPercent(100)
    setStatus('completed')
    setStage('已载入历史剪辑')
    setVideoPath(run.sourceVideo)
  }
  useEffect(() => {
    let cancelled = false
    if (typeof window.basketballApp?.listRuns === 'function') {
      appApi.listRuns().then(runs => {
        if (cancelled) return
        setHistory(runs)
        const previous = runs.find(run => run.sourceVideo === videoPath)
        if (previous) restore(previous)
        else if (!videoPath && runs.length) restore(runs[0])
      }).catch(() => { if (!cancelled) setStage('无法读取历史记录，可以开始新剪辑') })
    }
    return () => { cancelled = true }
  }, [])
  const isStartDisabled = isRunning || videoPath.trim().length === 0 || outputDir.trim().length === 0

  useEffect(() => {
    const unsubscribe = appApi.onAnalysisProgress((payload) => {
      setStage(payload.phase || '处理中')
      setProgressPercent(old => Math.max(old, Math.min(100, payload.progress || 0)))
      if (payload.status && payload.status !== 'completed') {
        setStatus(payload.status)
      }
    })

    return () => {
      unsubscribe()
    }
  }, [])

  const runAnalysis = async (targetVideoPath: string) => {
    setSummary(initialSummary)
    setStage('准备启动')
    setProgressPercent(0)
    setStatus('running')
    const nextSummary = await appApi.startAnalysis(targetVideoPath, outputDir, sensitivity)
    if (!nextSummary || !Array.isArray(nextSummary.clusters) || !Array.isArray(nextSummary.clips)) {
      throw new Error('后端返回结果格式异常，请检查 Python 运行环境与日志。')
    }
    setStage('分析完成')
    setProgressPercent(100)
    setStatus(nextSummary.status || 'completed')
    setSummary(nextSummary)
    setHistory(old => [nextSummary, ...old.filter(r => r.runId !== nextSummary.runId)])
  }

  const handleStart = async () => {
    if (isStartDisabled) {
      return
    }
    try {
      setStatus('preparing')
      setProgressPercent(0)
      setStage('检查视频与机位')
      const prepared = await appApi.prepareVideo(videoPath)
      if (prepared && prepared.needs_calibration) {
        setCalibration({
          open: true,
          previewImage: prepared.preview_image ?? null,
          autoSuggestion: prepared.auto_suggestion ?? null,
          pendingVideoPath: videoPath,
          warning: prepared.warning ?? null
        })
        return
      }
      await runAnalysis(videoPath)
    } catch (error) {
      const message = error instanceof Error ? error.message : '分析失败'
      setStage(`分析失败：${message}`)
      setProgressPercent(0)
      setStatus('failed')
    }
  }

  const handleCalibrationConfirm = async (roi: { x1: number; y1: number; x2: number; y2: number }) => {
    const targetVideoPath = calibration.pendingVideoPath
    setCalibration({ open: false, previewImage: null, autoSuggestion: null, pendingVideoPath: '', warning: null })
    try {
      await appApi.savePendingRoi(targetVideoPath, `${roi.x1},${roi.y1},${roi.x2},${roi.y2}`)
      await runAnalysis(targetVideoPath)
    } catch (error) {
      const message = error instanceof Error ? error.message : '分析失败'
      setStage(`分析失败：${message}`)
      setProgressPercent(0)
      setStatus('failed')
    }
  }

  const handleRecalibrate = async () => {
    if (!summary.sourceVideo) return
    try {
      await appApi.clearVideoRoi(summary.sourceVideo)
      setSummary(initialSummary)
      setStage('重新标定')
      setProgressPercent(0)
      setStatus('idle')
      const prepared = await appApi.prepareVideo(summary.sourceVideo)
      if (prepared && prepared.needs_calibration) {
        setCalibration({
          open: true,
          previewImage: prepared.preview_image ?? null,
          autoSuggestion: prepared.auto_suggestion ?? null,
          pendingVideoPath: summary.sourceVideo,
          warning: prepared.warning ?? null
        })
      } else {
        await runAnalysis(summary.sourceVideo)
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : '重新标定失败'
      setStage(`重新标定失败：${message}`)
      setStatus('failed')
    }
  }

  const handleCalibrationCancel = () => {
    setStatus('idle')
    setStage('已取消标定')
    setCalibration({ open: false, previewImage: null, autoSuggestion: null, pendingVideoPath: '', warning: null })
  }

  const handleChooseVideo = async () => {
    const selectedVideo = await appApi.chooseVideo()
    if (selectedVideo) {
      setVideoPath(selectedVideo)
      setSummary(initialSummary)
      setStatus('idle')
      setStage('准备启动')
      setProgressPercent(0)
    }
  }

  const handleChooseOutputDir = async () => {
    const selectedDirectory = await appApi.chooseDirectory()
    if (selectedDirectory) {
      setOutputDir(selectedDirectory)
    }
  }

  const handleOpenOutputDirectory = async () => {
    if (summary.outputDirectory) {
      await appApi.openPath(summary.outputDirectory).catch(e => setStage(String(e)))
    }
  }

  const handleOpenConcatenatedVideo = async () => {
    if (summary.concatenatedVideoPath) {
      await appApi.openPath(summary.concatenatedVideoPath).catch(e => setStage(String(e)))
    }
  }

  const handleRename = async (clusterId: string, displayName: string) => {
    try {
      await appApi.renameCluster(summary.runId, clusterId, displayName)
    } catch (e) {
      setStage(String(e))
      return
    }
    setHistory(old => old.map(r => r.runId === summary.runId
      ? { ...r, clusters: r.clusters.map(c => c.clusterId === clusterId ? { ...c, displayName } : c) } : r))
    setSummary((current) => ({
      ...current,
      clusters: current.clusters.map((cluster) =>
        cluster.clusterId === clusterId ? { ...cluster, displayName } : cluster,
      ),
    }))
  }

  const handleExport = async (clusterId: string) => {
    const destinationDir = await appApi.chooseDirectory()
    if (!destinationDir) {
      setStage('已取消导出')
      return
    }
    try {
      await appApi.exportCluster(summary.runId, clusterId, destinationDir)
      setStage(`分组 ${clusterId} 导出完成`)
    } catch (error) {
      const message = error instanceof Error ? error.message : '导出失败'
      setStage(`导出失败：${message}`)
    }
  }

  return (
    <main className="app-shell">
      <header className="mast">
        <div>
          <div className="eyebrow">Basketball Shot Clipper　/　2.3</div>
          <h1>篮球进球片段剪辑器</h1>
          <p>导入篮球视频即可自动检测进球并剪出精彩片段，支持固定机位与手持动态机位。</p>
        </div>
        {history.length > 0 && <label className="history">历史剪辑
          <select className="text-input" disabled={isRunning} value={summary.runId} onChange={e => {
            const run = history.find(r => r.runId === e.target.value)
            if (run) restore(run)
          }}>
            <option value="" disabled>选择已完成的剪辑</option>
            {history.map(run => <option key={run.runId} value={run.runId}>
              {run.runId} · {run.clips.length} 段
            </option>)}
          </select>
        </label>}
      </header>
      <section className="workspace-grid">
        <aside className="sidebar">
        <ImportVideoForm
          videoPath={videoPath}
          outputDir={outputDir}
          sensitivity={sensitivity}
          onVideoPathChange={value => {
            setVideoPath(value)
            setSummary(initialSummary)
            setStage('准备启动')
            setStatus('idle')
            setProgressPercent(0)
          }}
          onOutputDirChange={setOutputDir}
          onSensitivityChange={setSensitivity}
          onChooseVideo={handleChooseVideo}
          onChooseOutputDir={handleChooseOutputDir}
          onStart={handleStart}
          isStartDisabled={isStartDisabled}
          isRunning={isRunning}
        />
        <ProgressPanel
          stage={stage}
          status={isRunning ? 'running' : status}
          progressPercent={progressPercent}
          totalShots={summary.totalShots}
          outputDirectory={summary.outputDirectory}
          concatenatedVideoPath={summary.concatenatedVideoPath}
          onOpenOutputDirectory={handleOpenOutputDirectory}
          onOpenConcatenatedVideo={handleOpenConcatenatedVideo}
          onRecalibrate={handleRecalibrate}
          canRecalibrate={Boolean(summary.sourceVideo) && !isRunning && !summary.clips.some(c => c.ballEvidence?.startsWith('score_'))}
        />
        </aside>
        <ClusterGroupList
          key={summary.runId}
          onSave={async ids => (await appApi.exportSelection(summary.runId, ids)).path}
          onOpen={appApi.openPath}
          emptyMessage={isRunning ? '正在分析录像，完成后会显示候选片段。' :
            status === 'completed' ? '没有找到候选回合，可尝试灵敏模式或重新框选篮网。' : undefined}
          clusters={summary.clusters}
          clips={summary.clips}
          onRename={handleRename}
          onExport={handleExport}
        />
      </section>
      {calibration.open && calibration.previewImage ? (
        <CalibrationDialog
          previewImage={calibration.previewImage}
          autoSuggestion={calibration.autoSuggestion}
          warning={calibration.warning}
          onConfirm={handleCalibrationConfirm}
          onCancel={handleCalibrationCancel}
        />
      ) : null}
    </main>
  )
}
