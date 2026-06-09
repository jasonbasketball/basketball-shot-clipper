import type { AnalysisProgress } from './types'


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
  startAnalysis: async (videoPath: string, outputDir: string) => {
    return requireBridge().startAnalysis(videoPath, outputDir)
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
  listRuns: async () => requireBridge().listRuns(),
  chooseDirectory: async () => requireBridge().chooseDirectory(),
  chooseVideo: async () => requireBridge().chooseVideo(),
  openPath: async (targetPath: string) => requireBridge().openPath(targetPath),
}
