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
  { value: 'strict', label: '严格', hint: '必须看到球才保留，误报最少，可能漏个别进球' },
  { value: 'balanced', label: '均衡（推荐）', hint: '优先不漏球：只剔除“完全看不到球且网动很弱”的候选' },
  { value: 'sensitive', label: '灵敏', hint: '一个都不剔，全部保留，误报靠手动删' },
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
          value={videoPath}
          onChange={(event) => onVideoPathChange(event.target.value)}
          placeholder="D:\BOMBE篮球录像\比赛录像.mp4"
        />
      </label>
      <button className="secondary-button" type="button" onClick={onChooseVideo} disabled={isRunning}>
        选择视频
      </button>
      <label className="field-label">
        输出目录
        <input
          className="text-input"
          value={outputDir}
          onChange={(event) => onOutputDirChange(event.target.value)}
          placeholder="D:\篮球剪辑输出目录"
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
