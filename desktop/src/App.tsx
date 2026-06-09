import { useEffect, useState } from 'react'
import { appApi } from './api'
import { ClusterGroupList } from './components/ClusterGroupList'
import { ImportVideoForm } from './components/ImportVideoForm'
import { ProgressPanel } from './components/ProgressPanel'
import type { AnalysisSummary } from './types'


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


export function App() {
  const [videoPath, setVideoPath] = useState('/mnt/d/篮球视频.mp4')
  const [outputDir, setOutputDir] = useState('D:/WSL/BasketballShotClipperOutputs')
  const [stage, setStage] = useState('等待开始')
  const [status, setStatus] = useState('idle')
  const [progressPercent, setProgressPercent] = useState(0)
  const [summary, setSummary] = useState<AnalysisSummary>(initialSummary)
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

  const handleStart = async () => {
    if (isStartDisabled) {
      return
    }
    try {
      setSummary(initialSummary)
      setStage('准备启动')
      setProgressPercent(0)
      setStatus('running')
      const nextSummary = await appApi.startAnalysis(videoPath, outputDir)
      if (!nextSummary || !Array.isArray(nextSummary.clusters) || !Array.isArray(nextSummary.clips)) {
        throw new Error('后端返回结果格式异常，请检查 Python 运行环境与日志。')
      }
      setStage('分析完成')
      setProgressPercent(100)
      setStatus(nextSummary.status || 'completed')
      setSummary(nextSummary)
    } catch (error) {
      const message = error instanceof Error ? error.message : '分析失败'
      setStage(`分析失败：${message}`)
      setProgressPercent(0)
      setStatus('failed')
    }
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
        <p className="eyebrow">桌面视频分析</p>
        <h1>篮球进球片段剪辑器</h1>
        <p className="hero-copy">导入一段篮球视频后即可开始分析。</p>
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
          <strong>验证样例：</strong> D:\篮球视频.mp4
        </aside>
      </section>

      <section className="workspace-grid">
        <ImportVideoForm
          videoPath={videoPath}
          outputDir={outputDir}
          onVideoPathChange={setVideoPath}
          onOutputDirChange={setOutputDir}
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
        />
        <ClusterGroupList
          clusters={summary.clusters}
          clips={summary.clips}
          onRename={handleRename}
          onExport={handleExport}
        />
      </section>
    </main>
  )
}
