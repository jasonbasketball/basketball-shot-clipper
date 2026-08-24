type ProgressPanelProps = {
  stage: string
  status: string
  progressPercent: number
  totalShots?: number
  outputDirectory?: string | null
  concatenatedVideoPath?: string | null
  onOpenOutputDirectory?: () => void | Promise<void>
  onOpenConcatenatedVideo?: () => void | Promise<void>
  onRecalibrate?: () => void
  canRecalibrate?: boolean
}


export function ProgressPanel({
  stage,
  status,
  progressPercent,
  totalShots,
  outputDirectory,
  concatenatedVideoPath,
  onOpenOutputDirectory,
  onOpenConcatenatedVideo,
  onRecalibrate,
  canRecalibrate,
}: ProgressPanelProps) {
  const percent = Math.max(0, Math.min(100, Math.round(progressPercent)))
  const statusLabelMap: Record<string, string> = {
    idle: '就绪',
    running: '执行中',
    completed: '已完成',
    failed: '失败',
  }
  const statusLabel = statusLabelMap[status] ?? status

  const phaseSteps = [
    { label: '相机分析', threshold: 2 },
    { label: '篮筐定位', threshold: 5 },
    { label: '进球检测', threshold: 8 },
    { label: '片段提取', threshold: 58 },
    { label: '拼接输出', threshold: 96 },
  ]

  return (
    <section className="panel progress-panel">
      <div className="progress-header">
        <h2><span className="bar" />剪辑进度</h2>
        <span className={`status-pill status-pill-${status}`}>{statusLabel}</span>
      </div>

      <div
        className="progress-track"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-label="剪辑进度"
      >
        <div
          className={`progress-fill ${status === 'running' ? 'is-running' : ''}`}
          style={{ width: `${Math.max(status === 'running' ? 3 : 0, percent)}%` }}
        />
      </div>

      <p className="progress-caption">{percent}% · {stage}</p>
      <ul className="phase-list">
        {phaseSteps.map((step, index) => {
          const isDone = percent >= step.threshold
          const nextThreshold = index + 1 < phaseSteps.length ? phaseSteps[index + 1].threshold : 100
          const isActive = !isDone && status === 'running' && percent >= (index === 0 ? 0 : phaseSteps[index].threshold)
            && percent < nextThreshold
          return (
            <li key={step.label} className={`phase-chip ${isDone ? 'is-done' : ''} ${isActive ? 'is-active' : ''}`}>
              {step.label}
            </li>
          )
        })}
      </ul>

      {typeof totalShots === 'number' ? <p className="status-line">检测到的进球数：{totalShots}</p> : null}
      {outputDirectory ? <p className="status-line">输出目录：{outputDirectory}</p> : null}
      {concatenatedVideoPath ? <p className="status-line">复盘视频：{concatenatedVideoPath}</p> : null}
      <div className="button-row">
        <button
          className="secondary-button"
          type="button"
          disabled={!outputDirectory}
          onClick={onOpenOutputDirectory}
        >
          打开输出目录
        </button>
        <button
          className="secondary-button"
          type="button"
          disabled={!concatenatedVideoPath}
          onClick={onOpenConcatenatedVideo}
        >
          打开复盘视频
        </button>
        <button
          className="secondary-button"
          type="button"
          disabled={!canRecalibrate || !onRecalibrate}
          onClick={onRecalibrate}
          title="删除当前视频的标定, 重新弹出标定对话框"
        >
          重新选择 ROI
        </button>
      </div>
    </section>
  )
}
