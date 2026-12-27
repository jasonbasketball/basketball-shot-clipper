import { useState } from 'react'
import type { ClipSummary, ClusterSummary } from '../types'
import { ClipModal } from './ClipModal'
import { ClipPlayer } from './ClipPlayer'
import { ExportActions } from './ExportActions'
import { RenameClusterForm } from './RenameClusterForm'

type ClusterGroupListProps = {
  clusters: ClusterSummary[]
  clips: ClipSummary[]
  onRename: (clusterId: string, displayName: string) => void
  onExport?: (clusterId: string) => void
  onSave?: (ids: string[]) => Promise<string>
  onOpen?: (path: string) => Promise<void>
  emptyMessage?: string
}

export function ClusterGroupList({ clusters, clips, onRename, onExport = () => undefined,
  onSave, onOpen, emptyMessage }: ClusterGroupListProps) {
  const [playingClip, setPlayingClip] = useState<ClipSummary | null>(null)
  const [selected, setSelected] = useState(() => new Set(
    clips.filter(c => c.ballEvidence !== 'score_review').map(c => c.clipId)))
  const [busy, setBusy] = useState(false)
  const [saved, setSaved] = useState('')
  const [error, setError] = useState('')
  const update = (ids: Set<string>) => {
    setSelected(ids)
    setSaved('')
    setError('')
  }
  const toggle = (id: string) => {
    const next = new Set(selected)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    update(next)
  }
  const save = async () => {
    if (!onSave || busy || !selected.size) return
    setBusy(true)
    setError('')
    setSaved('')
    try {
      setSaved(await onSave([...selected]))
    } catch (e) {
      setError(e instanceof Error ? e.message : '导出失败，请检查片段路径')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="panel cluster-panel">
      <div className="review-head">
        <h2><span className="bar" />片段复核</h2>
        {clips.length > 0 && onSave && <div className="selection-tools">
          <span aria-live="polite">已选 {selected.size} / {clips.length} 段</span>
          <button className="ghost-button" disabled={busy}
            onClick={() => update(selected.size === clips.length ? new Set() : new Set(clips.map(c => c.clipId)))}>
            {selected.size === clips.length ? '清空选择' : '全选'}
          </button>
          <button className="btn btn-primary" disabled={busy || !selected.size} onClick={save}>
            {busy ? '正在拼接…' : '另存精选集'}
          </button>
        </div>}
      </div>
      {saved && <div className="saved-video" role="status">
        <span>已保存到成片目录 · {saved.split(/[\\/]/).pop()}</span>
        <button className="ghost-button" onClick={() => onOpen?.(saved).catch(e => setError(String(e)))}>播放精选集</button>
      </div>}
      {error && <p role="alert">{error}</p>}
      {clips.length === 0 && <div className="empty-state">
        <svg viewBox="0 0 420 200" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
          <rect x="8" y="8" width="404" height="184" rx="3" />
          <path d="M210 8v184M8 62h80v76H8m404-76h-80v76h80M8 20h38a83 83 0 0 1 0 160H8m404-160h-38a83 83 0 0 0 0 160h38" />
          <circle cx="210" cy="100" r="32"/><circle cx="88" cy="100" r="27"/><circle cx="332" cy="100" r="27"/>
          <path d="M202 87v26l22-13z" fill="var(--accent)" stroke="none"/>
        </svg>
        <p>{emptyMessage || '选择一段比赛录像，剪辑完成后可在这里逐段播放。'}</p>
        <span>取消勾选即可移出精选集，原片和完整集锦都会保留。</span>
      </div>}
      <div className="cluster-list">
        {clusters.map((cluster) => {
          const clusterClips = clips.filter((clip) => clip.clusterId === cluster.clusterId)
          return (
            <article className="cluster-card" key={cluster.clusterId}>
              <div className="cluster-head">
                <RenameClusterForm clusterId={cluster.clusterId} displayName={cluster.displayName} onRename={onRename} />
                <ExportActions clusterId={cluster.clusterId} onExport={onExport} />
              </div>
              <ul className="clip-list">
                {clusterClips.map((clip) => (
                  <ClipPlayer key={clip.clipId} clip={clip} onPlay={setPlayingClip}
                    chosen={selected.has(clip.clipId)} disabled={busy}
                    onChange={onSave ? () => toggle(clip.clipId) : undefined} />
                ))}
              </ul>
            </article>
          )
        })}
      </div>
      <ClipModal clip={playingClip} onClose={() => setPlayingClip(null)} />
    </section>
  )
}
