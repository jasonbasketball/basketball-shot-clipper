export type Sensitivity = 'strict' | 'balanced' | 'sensitive'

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
  confidence?: number | null
  ballEvidence?: string | null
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

export type PrepareVideoResult = {
  needs_calibration?: boolean
  preview_image?: string | null
  auto_suggestion?: number[] | null
  warning?: string | null
}

declare global {
  interface Window {
    basketballApp: {
      healthcheck: () => Promise<{ ok: boolean }>
      startAnalysis: (videoPath: string, outputDir: string, options?: { sensitivity?: string }) => Promise<AnalysisSummary>
      prepareVideo: (videoPath: string) => Promise<PrepareVideoResult>
      savePendingRoi: (videoPath: string, roi: string) => Promise<{ ok: boolean }>
      clearVideoRoi: (videoPath: string) => Promise<{ ok: boolean }>
      mediaUrl: (filePath: string) => string
      onAnalysisProgress: (callback: (payload: AnalysisProgress) => void) => () => void
      renameCluster: (runId: string, clusterId: string, displayName: string) => Promise<RenameClusterResult>
      exportCluster: (runId: string, clusterId: string, destinationDir: string) => Promise<ExportClusterResult>
      exportSelection: (runId: string, ids: string[]) => Promise<{ path: string; count: number }>
      listRuns: () => Promise<AnalysisSummary[]>
      chooseDirectory: () => Promise<string | null>
      chooseVideo: () => Promise<string | null>
      openPath: (targetPath: string) => Promise<void>
    }
  }
}
