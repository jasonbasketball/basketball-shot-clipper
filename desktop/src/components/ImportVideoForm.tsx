import type { Sensitivity } from '../types'

type ImportVideoFormProps = {
  videoPath: string
  outputDir: string
  sensitivity: Sensitivity
  onVideoPathChange: (value: string) => void
  onOutputDirChange: (value: string) => void
  onSensitivityChange: (value: Sensitivity) => void
  onChooseVideo: () => void | Promise<void>
  onChooseOutputDir: () => void | Promise<void>
  onStart: () => void
  isStartDisabled?: boolean
  isRunning?: boolean
}

const SENSITIVITY_OPTIONS: { value: Sensitivity; label: string; hint: string }[] = [
  { value: 'strict', label: '严格', hint: '优先保留筐边动作明显的回合，可能漏掉遮挡下的进球。' },
  { value: 'balanced', label: '均衡（推荐）', hint: '自动识别机位。直播画面的比分条可用时，结合筐边动作定位。' },
  { value: 'sensitive', label: '灵敏', hint: '保留更多疑似进球，适合逐段复核。' },
]

export function ImportVideoForm({
  videoPath,
  outputDir,
  sensitivity,
  onVideoPathChange,
  onOutputDirChange,
  onSensitivityChange,
  onChooseVideo,
  onChooseOutputDir,
  onStart,
  isStartDisabled = false,
  isRunning = false,
}: ImportVideoFormProps) {
  const current = SENSITIVITY_OPTIONS.find((option) => option.value === sensitivity)
  return (
    <section className="panel import-panel">
      <h2><span className="bar" />导入视频</h2>
      <label className="field-label">
        源视频路径
        <input
          className="text-input"
          value={videoPath} disabled={isRunning}
          onChange={(event) => onVideoPathChange(event.target.value)}
          placeholder="D:\篮球剪辑\01_原始录像\比赛录像.mp4"
        />
      </label>
      <button className="secondary-button" type="button" onClick={onChooseVideo} disabled={isRunning}>
        选择视频
      </button>
      <label className="field-label">
        输出目录
        <input
          className="text-input"
          value={outputDir} disabled={isRunning}
          onChange={(event) => onOutputDirChange(event.target.value)}
          placeholder="D:\篮球剪辑\02_剪辑成片"
        />
      </label>
      <button className="secondary-button" type="button" onClick={onChooseOutputDir} disabled={isRunning}>
        选择输出文件夹
      </button>
      <label className="field-label">
        检测灵敏度
        <select
          className="text-input"
          value={sensitivity}
          onChange={(event) => onSensitivityChange(event.target.value as Sensitivity)}
          disabled={isRunning}
        >
          {SENSITIVITY_OPTIONS.map((option) => (
            <option key={option.value} value={option.value}>{option.label}</option>
          ))}
        </select>
      </label>
      {current ? <p className="status-line" style={{ marginTop: '-6px' }}>{current.hint}</p> : null}
      <button className="primary-button" type="button" disabled={isStartDisabled || isRunning} onClick={onStart}>
        {isRunning ? '剪辑进行中…' : '开始剪辑'}
      </button>
    </section>
  )
}
