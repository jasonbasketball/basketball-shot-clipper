import { useEffect, useRef } from 'react'
import { appApi } from '../api'
import type { ClipSummary } from '../types'

type ClipModalProps = {
  clip: ClipSummary | null
  onClose: () => void
}

export function ClipModal({ clip, onClose }: ClipModalProps) {
  const videoRef = useRef<HTMLVideoElement>(null)

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    if (clip) {
      window.addEventListener('keydown', onKey)
      return () => window.removeEventListener('keydown', onKey)
    }
    return undefined
  }, [clip, onClose])

  if (!clip) return null
  const fileName = clip.clipPath.split(/[\\/]/).pop() || clip.clipPath
  const clipUrl = appApi.mediaUrl(clip.clipPath)

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <p className="modal-title">{fileName}</p>
          <button className="ghost-button" type="button" onClick={onClose}>关闭</button>
        </div>
        <div className="modal-body">
          <video ref={videoRef} src={clipUrl} controls autoPlay />
        </div>
        <div className="modal-foot">
          <button className="secondary-button" type="button" onClick={() => appApi.openPath(clip.clipPath)}>
            用默认播放器打开
          </button>
        </div>
      </div>
    </div>
  )
}
