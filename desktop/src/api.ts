import type { AnalysisProgress, PrepareVideoResult } from './types'


const getBridge = () => (typeof window === 'undefined' ? undefined : window.basketballApp)

const requireBridge = () => {
  const bridge = getBridge()
  if (!bridge) {
    throw new Error('Desktop bridge is not available')
  }
  return bridge
}


export const appApi = {
  healthcheck: async () => {
    return requireBridge().healthcheck()
  },
  startAnalysis: async (videoPath: string, outputDir: string, sensitivity?: string) => {
    return requireBridge().startAnalysis(videoPath, outputDir, sensitivity ? { sensitivity } : {})
  },
  prepareVideo: async (videoPath: string): Promise<PrepareVideoResult> => {
    const bridge = getBridge()
    return bridge ? bridge.prepareVideo(videoPath) : { needs_calibration: false }
  },
  savePendingRoi: async (videoPath: string, roi: string) => {
    return requireBridge().savePendingRoi(videoPath, roi)
  },
  clearVideoRoi: async (videoPath: string) => {
    return requireBridge().clearVideoRoi(videoPath)
  },
  mediaUrl: (filePath: string): string => {
    const bridge = getBridge()
    if (bridge && typeof bridge.mediaUrl === 'function') {
      return bridge.mediaUrl(filePath)
    }
    return ''
  },
  onAnalysisProgress: (callback: (payload: AnalysisProgress) => void) => {
    const bridge = getBridge()
    if (!bridge || typeof bridge.onAnalysisProgress !== 'function') {
      return () => undefined
    }
    return bridge.onAnalysisProgress(callback)
  },
  renameCluster: async (runId: string, clusterId: string, displayName: string) =>
    requireBridge().renameCluster(runId, clusterId, displayName),
  exportCluster: async (runId: string, clusterId: string, destinationDir: string) =>
    requireBridge().exportCluster(runId, clusterId, destinationDir),
  exportSelection: async (runId: string, ids: string[]) => requireBridge().exportSelection(runId, ids),
  listRuns: async () => requireBridge().listRuns(),
  chooseDirectory: async () => requireBridge().chooseDirectory(),
  chooseVideo: async () => requireBridge().chooseVideo(),
  openPath: async (targetPath: string) => requireBridge().openPath(targetPath),
}
