type ImportVideoFormProps = {
  videoPath: string
  outputDir: string
  onVideoPathChange: (value: string) => void
  onOutputDirChange: (value: string) => void
  onChooseVideo: () => void | Promise<void>
  onChooseOutputDir: () => void | Promise<void>
  onStart: () => void
  isStartDisabled?: boolean
  isRunning?: boolean
}


export function ImportVideoForm({
  videoPath,
  outputDir,
  onVideoPathChange,
  onOutputDirChange,
  onChooseVideo,
  onChooseOutputDir,
  onStart,
  isStartDisabled = false,
  isRunning = false,
}: ImportVideoFormProps) {
  return (
    <section className="panel import-panel">
      <h2>导入视频</h2>
      <label className="field-label">
        源视频路径
        <input
          className="text-input"
          value={videoPath}
          onChange={(event) => onVideoPathChange(event.target.value)}
          placeholder="/mnt/d/篮球视频.mp4"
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
          placeholder="D:/WSL/BasketballShotClipperOutputs"
        />
      </label>
      <button className="secondary-button" type="button" onClick={onChooseOutputDir} disabled={isRunning}>
        选择输出文件夹
      </button>
      <button className="primary-button" type="button" disabled={isStartDisabled || isRunning} onClick={onStart}>
        {isRunning ? '剪辑进行中...' : '开始剪辑'}
      </button>
    </section>
  )
}
