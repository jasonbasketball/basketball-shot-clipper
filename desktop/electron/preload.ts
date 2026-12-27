import { contextBridge, ipcRenderer, type IpcRendererEvent } from 'electron'


contextBridge.exposeInMainWorld('basketballApp', {
  healthcheck: async () => ipcRenderer.invoke('healthcheck'),
  startAnalysis: async (videoPath: string, outputDir: string, options?: { sensitivity?: string }) =>
    ipcRenderer.invoke('start-analysis', videoPath, outputDir, options ?? {}),
  prepareVideo: async (videoPath: string) => ipcRenderer.invoke('prepare-video', videoPath),
  savePendingRoi: async (videoPath: string, roi: string) => ipcRenderer.invoke('save-pending-roi', videoPath, roi),
  clearVideoRoi: async (videoPath: string) => ipcRenderer.invoke('clear-video-roi', videoPath),
  mediaUrl: (filePath: string) => {
    if (!filePath) return ''
    return `bsclip://file/${filePath.replace(/\\/g, '/').split('/').map(encodeURIComponent).join('/')}`
  },
  onAnalysisProgress: (callback: (payload: {
    phase: string
    current: number
    total: number
    progress: number
    status: string
  }) => void) => {
    const listener = (_event: IpcRendererEvent, payload: {
      phase: string
      current: number
      total: number
      progress: number
      status: string
    }) => {
      callback(payload)
    }
    ipcRenderer.on('analysis-progress', listener)
    return () => {
      ipcRenderer.removeListener('analysis-progress', listener)
    }
  },
  renameCluster: async (runId: string, clusterId: string, displayName: string) =>
    ipcRenderer.invoke('rename-cluster', runId, clusterId, displayName),
  exportCluster: async (runId: string, clusterId: string, destinationDir: string) =>
    ipcRenderer.invoke('export-cluster', runId, clusterId, destinationDir),
  exportSelection: async (runId: string, ids: string[]) => ipcRenderer.invoke('export-selection', runId, ids),
  listRuns: async () => ipcRenderer.invoke('list-runs'),
  chooseDirectory: async () => ipcRenderer.invoke('choose-directory'),
  chooseVideo: async () => ipcRenderer.invoke('choose-video'),
  openPath: async (targetPath: string) => ipcRenderer.invoke('open-path', targetPath),
})
