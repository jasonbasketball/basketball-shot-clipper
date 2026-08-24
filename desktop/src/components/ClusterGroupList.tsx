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
}


export function ClusterGroupList({ clusters, clips, onRename, onExport = () => undefined }: ClusterGroupListProps) {
  const [playingClip, setPlayingClip] = useState<ClipSummary | null>(null)

  return (
    <section className="panel cluster-panel">
      <h2><span className="bar" />进球片段</h2>
      {clusters.length === 0 ? (
        <p className="empty-state">运行一次剪辑后，这里会按球员自动分组并展示进球片段（点击可播放）。</p>
      ) : null}
      <div className="cluster-list">
        {clusters.map((cluster) => {
          const clusterClips = clips.filter((clip) => clip.clusterId === cluster.clusterId)
          return (
            <article className="cluster-card" key={cluster.clusterId}>
              <div className="cluster-head">
                <RenameClusterForm
                  clusterId={cluster.clusterId}
                  displayName={cluster.displayName}
                  onRename={onRename}
                />
                <ExportActions clusterId={cluster.clusterId} onExport={onExport} />
              </div>
              <ul className="clip-list">
                {clusterClips.map((clip) => (
                  <ClipPlayer key={clip.clipId} clip={clip} onPlay={setPlayingClip} />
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
