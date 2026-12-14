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
  const [videoPath, setVideoPath] = usePersistedState('bsc.lastVideoPath', '')
  const [outputDir, setOutputDir] = usePersistedState('bsc.lastOutputDir', 'D:\\篮球剪辑输出目录')
  const [sensitivity, setSensitivity] = usePersistedState<Sensitivity>('bsc.sensitivity', 'balanced')
  const [stage, setStage] = useState('准备启动')
  const [status, setStatus] = useState('idle')
  const [progressPercent, setProgressPercent] = useState(0)
  const [summary, setSummary] = useState<AnalysisSummary>(initialSummary)
  const [calibration, setCalibration] = useState<CalibrationState>({
    open: false,
    previewImage: null,
    autoSuggestion: null,
    pendingVideoPath: '',
    warning: null
  })
  const isRunning = status === 'running'
  const isStartDisabled = isRunning || videoPath.trim().length === 0 || outputDir.trim().length === 0

  useEffect(() => {
    const unsubscribe = appApi.onAnalysisProgress((payload) => {
      setStage(payload.phase || '处理中')
      setProgressPercent(Math.max(0, Math.min(100, payload.progress || 0)))
      if (payload.status) {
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
  }

  const handleStart = async () => {
    if (isStartDisabled) {
      return
    }
    try {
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
    setCalibration({ open: false, previewImage: null, autoSuggestion: null, pendingVideoPath: '', warning: null })
  }

  const handleChooseVideo = async () => {
    const selectedVideo = await appApi.chooseVideo()
    if (selectedVideo) {
      setVideoPath(selectedVideo)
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
      await appApi.openPath(summary.outputDirectory)
    }
  }

  const handleOpenConcatenatedVideo = async () => {
    if (summary.concatenatedVideoPath) {
      await appApi.openPath(summary.concatenatedVideoPath)
    }
  }

  const handleRename = async (clusterId: string, displayName: string) => {
    await appApi.renameCluster(summary.runId, clusterId, displayName)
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
      <section className="hero-panel">
        <p className="eyebrow">桌面视频分析 · v2.2 自适应</p>
        <h1>篮球进球片段剪辑器</h1>
        <p className="hero-copy">导入篮球视频即可自动检测进球并剪出精彩片段，支持固定机位与手持动态机位。</p>
        <div className="hero-stats">
          <article className="hero-stat-card">
            <p className="hero-stat-label">当前状态</p>
            <p className="hero-stat-value">{isRunning ? '剪辑中' : status === 'completed' ? '已完成' : '待开始'}</p>
          </article>
          <article className="hero-stat-card">
            <p className="hero-stat-label">进球结果</p>
            <p className="hero-stat-value">{summary.totalShots} 球</p>
          </article>
          <article className="hero-stat-card">
            <p className="hero-stat-label">输出片段</p>
            <p className="hero-stat-value">{summary.clips.length} 段</p>
          </article>
        </div>
        <aside className="sample-hint">
          <strong>使用提示：</strong>手持/摇镜的动态机位视频会自动识别并跟踪篮筐，无需标定；固定机位首次处理时需框选一次篮筐网区。
        </aside>
      </section>

      <section className="workspace-grid">
        <ImportVideoForm
          videoPath={videoPath}
          outputDir={outputDir}
          sensitivity={sensitivity}
          onVideoPathChange={setVideoPath}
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
          status={status}
          progressPercent={progressPercent}
          totalShots={summary.totalShots}
          outputDirectory={summary.outputDirectory}
          concatenatedVideoPath={summary.concatenatedVideoPath}
          onOpenOutputDirectory={handleOpenOutputDirectory}
          onOpenConcatenatedVideo={handleOpenConcatenatedVideo}
          onRecalibrate={handleRecalibrate}
          canRecalibrate={Boolean(summary.sourceVideo) && status !== 'running'}
        />
        <ClusterGroupList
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
