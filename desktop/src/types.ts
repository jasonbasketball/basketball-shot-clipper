export type ClusterSummary = {
  clusterId: string
  displayName: string
  clipIds: string[]
}

export type ClipSummary = {
  clipId: string
  clusterId: string
  clipPath: string
  thumbnailPath?: string | null
  timestampSeconds: number
  shotIndex: number
}

export type AnalysisSummary = {
  sourceVideo: string
  runId: string
  status: string
  totalShots: number
  outputDirectory?: string | null
  concatenatedVideoPath?: string | null
  clusters: ClusterSummary[]
  clips: ClipSummary[]
}

export type AnalysisProgress = {
  phase: string
  current: number
  total: number
  progress: number
  status: string
}

export type RenameClusterResult = {
  ok: boolean
  clusterId: string
  displayName: string
}

export type ExportClusterResult = {
  ok: boolean
  clusterId: string
  exportedPaths: string[]
}

declare global {
  interface Window {
    basketballApp: {
      healthcheck: () => Promise<{ ok: boolean }>
      startAnalysis: (videoPath: string, outputDir: string) => Promise<AnalysisSummary>
      onAnalysisProgress: (callback: (payload: AnalysisProgress) => void) => () => void
      renameCluster: (runId: string, clusterId: string, displayName: string) => Promise<RenameClusterResult>
      exportCluster: (runId: string, clusterId: string, destinationDir: string) => Promise<ExportClusterResult>
      listRuns: () => Promise<AnalysisSummary[]>
      chooseDirectory: () => Promise<string | null>
      chooseVideo: () => Promise<string | null>
      openPath: (targetPath: string) => Promise<void>
    }
  }
}
