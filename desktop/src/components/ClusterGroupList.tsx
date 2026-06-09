import type { ClipSummary, ClusterSummary } from '../types'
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
  return (
    <section className="panel cluster-panel">
      <h2>分组片段</h2>
      {clusters.length === 0 ? (
        <p className="empty-state">运行一次剪辑后，这里会展示自动分组结果与片段列表。</p>
      ) : null}
      <div className="cluster-list">
        {clusters.map((cluster) => {
          const clusterClips = clips.filter((clip) => clip.clusterId === cluster.clusterId)
          return (
            <article className="cluster-card" key={cluster.clusterId}>
              <RenameClusterForm
                clusterId={cluster.clusterId}
                displayName={cluster.displayName}
                onRename={onRename}
              />
              <ExportActions clusterId={cluster.clusterId} onExport={onExport} />
              <ul className="clip-list">
                {clusterClips.map((clip) => (
                  <li key={clip.clipId}>
                    <ClipPlayer clipPath={clip.clipPath} />
                  </li>
                ))}
              </ul>
            </article>
          )
        })}
      </div>
    </section>
  )
}
