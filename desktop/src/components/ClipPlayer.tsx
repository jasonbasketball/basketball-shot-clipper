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

const BALL_LABELS: Record<string, string> = {
  ball_descend: '球下落',
  in_basket: '球入筐',
  ball_near: '球近筐',
  ball_sparse: '瞥见球',
  ball_far: '球较远',
  no_ball: '未见球',
  no_model: '免验证',
  skip: '免验证',
}

export function ClipPlayer({ clip, onPlay }: ClipPlayerProps) {
  const fileName = clip.clipPath.split(/[\\/]/).pop() || clip.clipPath
  const thumbUrl = clip.thumbnailPath ? appApi.mediaUrl(clip.thumbnailPath) : ''
  const clipUrl = appApi.mediaUrl(clip.clipPath)
  const confPct =
    typeof clip.confidence === 'number' && Number.isFinite(clip.confidence)
      ? Math.round(clip.confidence * 100)
      : null
  const ballLabel = clip.ballEvidence ? BALL_LABELS[clip.ballEvidence] : null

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
          {confPct !== null && (
            <span className="clip-conf" title="检测置信度">{confPct}%</span>
          )}
        </div>
        <div className="clip-meta">
          <p className="clip-name">{fileName}</p>
          <div className="clip-sub">
            <span className="clip-time">@ {formatTime(clip.timestampSeconds)}</span>
            <span>#{clip.shotIndex}</span>
          </div>
          {ballLabel && (
            <span className={`clip-evidence ev-${clip.ballEvidence}`}>{ballLabel}</span>
          )}
        </div>
      </div>
    </li>
  )
}
