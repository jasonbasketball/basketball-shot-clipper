import { appApi } from '../api'
import type { ClipSummary } from '../types'

type ClipPlayerProps = {
  clip: ClipSummary
  onPlay: (clip: ClipSummary) => void
}

const formatTime = (seconds: number): string => {
  if (!Number.isFinite(seconds)) return '--:--'
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}

export function ClipPlayer({ clip, onPlay }: ClipPlayerProps) {
  const fileName = clip.clipPath.split(/[\\/]/).pop() || clip.clipPath
  const thumbUrl = clip.thumbnailPath ? appApi.mediaUrl(clip.thumbnailPath) : ''
  const clipUrl = appApi.mediaUrl(clip.clipPath)

  return (
    <li>
      <div
        className="clip-card"
        role="button"
        tabIndex={0}
        onClick={() => onPlay(clip)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            onPlay(clip)
          }
        }}
        title={fileName}
      >
        <div className="clip-thumb">
          {thumbUrl ? (
            <img src={thumbUrl} alt={fileName} loading="lazy" />
          ) : (
            <video src={clipUrl} muted preload="metadata" />
          )}
          <div className="play-badge">
            <div className="triangle" />
          </div>
        </div>
        <div className="clip-meta">
          <p className="clip-name">{fileName}</p>
          <div className="clip-sub">
            <span className="clip-time">@ {formatTime(clip.timestampSeconds)}</span>
            <span>#{clip.shotIndex}</span>
          </div>
        </div>
      </div>
    </li>
  )
}
