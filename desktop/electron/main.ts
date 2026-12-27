import { BrowserWindow, app, dialog, ipcMain, protocol, session, shell } from 'electron'
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parsePythonCommandResult } from '../src/pythonApiProtocol'


const isPackaged = app.isPackaged
const desktopRoot = isPackaged
  ? path.resolve(__dirname, '..')
  : path.resolve(__dirname, '../..')
const repoRoot = path.resolve(desktopRoot, '..')
const rendererDistPath = isPackaged
  ? path.join(process.resourcesPath, 'app.asar', 'renderer', 'index.html')
  : path.join(desktopRoot, 'renderer', 'index.html')

const getBundledPythonPath = (): string | null => {
  if (!isPackaged) return null
  if (process.platform === 'win32') {
    return path.join(process.resourcesPath, 'python-embed', 'win-py', 'python.exe')
  }
  return null
}

const getBundledFfmpegPath = (): string | null => {
  if (!isPackaged) return null
  if (process.platform === 'win32') {
    return path.join(process.resourcesPath, 'python-embed', 'win-py', 'ffmpeg.exe')
  }
  return null
}

type PythonCandidate = {
  command: string
  preArgs: string[]
  bundled?: boolean
}

type PythonRuntime = {
  command: string
  preArgs: string[]
  argsPrefix: string[]
  cwd: string
  requirementsPath?: string
  pythonHome?: string
  bundled?: boolean
}

type RunProcessOptions = {
  onStdoutLine?: (line: string) => void
  onStderrLine?: (line: string) => void
}

type AnalysisProgressPayload = {
  phase: string
  current: number
  total: number
  progress: number
  status: 'running' | 'completed' | 'failed'
}

const requiredModules = ['cv2', 'numpy', 'yaml']
let pythonBootstrapPromise: Promise<void> | null = null
let pythonBootstrapDone = false

const isRecord = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === 'object'

// 本地媒体协议: bsclip://file/<绝对路径> -> 供渲染进程播放片段/显示缩略图
// 必须在 app ready 之前声明特权
protocol.registerSchemesAsPrivileged([
  {
    scheme: 'bsclip',
    privileges: {
      secure: true,
      supportFetchAPI: true,
      stream: true,
      bypassCSP: true,
    },
  },
])

const MIME_BY_EXT: Record<string, string> = {
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.mov': 'video/quicktime',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
}

const registerMediaProtocol = () => {
  protocol.handle('bsclip', (request) => {
    try {
      const url = new URL(request.url)
      // host 固定为 file, pathname 为路径 (Windows 盘符会被编码)
      let filePath = decodeURIComponent(url.pathname)
      if (filePath.startsWith('/')) {
        filePath = filePath.slice(1)
      }
      // Windows: /C:/... -> C:/...
      if (/^[a-zA-Z]%3A/.test(filePath)) {
        filePath = filePath.replace('%3A', ':')
      }
      if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
        return new Response('Not Found', { status: 404 })
      }
      const ext = path.extname(filePath).toLowerCase()
      const mime = MIME_BY_EXT[ext] ?? 'application/octet-stream'
      const body = fs.readFileSync(filePath)
      return new Response(new Uint8Array(body), {
        headers: { 'Content-Type': mime },
      })
    } catch (error) {
      return new Response('Bad Request', { status: 400 })
    }
  })
}

export const toMediaUrl = (filePath: string): string => {
  if (!filePath) return ''
  return `bsclip://file/${filePath.replace(/\\/g, '/')}`
}

const createLineParser = (callback?: (line: string) => void) => {
  let buffer = ''

  return {
    push(chunk: string) {
      if (!callback) {
        return
      }
      buffer += chunk
      const parts = buffer.split(/\r?\n/)
      buffer = parts.pop() ?? ''
      for (const line of parts) {
        const trimmed = line.trim()
        if (trimmed) {
          callback(trimmed)
        }
      }
    },
    flush() {
      if (!callback) {
        return
      }
      const trimmed = buffer.trim()
      if (trimmed) {
        callback(trimmed)
      }
      buffer = ''
    },
  }
}

const clampPercent = (value: number): number => Math.max(0, Math.min(100, value))

const phaseRanges: Record<string, { start: number; end: number }> = {
  相机分析: { start: 0, end: 2 },
  篮筐定位: { start: 2, end: 5 },
  定位篮筐: { start: 2, end: 5 },
  进球检测: { start: 5, end: 55 },
  球员追踪: { start: 55, end: 82 },
  片段提取: { start: 82, end: 96 },
  拼接输出: { start: 96, end: 99 },
}

const toProgressPercent = (phase: string, current: number, total: number): number => {
  if (phase === '完成') {
    return 100
  }

  const range = phaseRanges[phase]
  if (!range) {
    return 0
  }

  const normalizedTotal = total > 0 ? total : 1
  const ratio = Math.max(0, Math.min(1, current / normalizedTotal))
  return clampPercent(range.start + (range.end - range.start) * ratio)
}

const parseProgressLine = (line: string): AnalysisProgressPayload | null => {
  let payload: unknown
  try {
    payload = JSON.parse(line)
  } catch {
    return null
  }

  if (!isRecord(payload) || payload.event !== 'progress') {
    return null
  }

  const phase = typeof payload.phase === 'string' ? payload.phase : '处理中'
  const current = Number(payload.current)
  const total = Number(payload.total)
  const safeCurrent = Number.isFinite(current) ? current : 0
  const safeTotal = Number.isFinite(total) && total > 0 ? total : 1

  return {
    phase,
    current: safeCurrent,
    total: safeTotal,
    progress: toProgressPercent(phase, safeCurrent, safeTotal),
    status: phase === '完成' ? 'completed' : 'running',
  }
}

const runProcess = (
  command: string,
  args: string[],
  cwd: string,
  env: NodeJS.ProcessEnv = process.env,
  options: RunProcessOptions = {},
) =>
  new Promise<{ code: number | null; stdout: string; stderr: string }>((resolve, reject) => {
    const child = spawn(command, args, { cwd, env })

    let stdout = ''
    let stderr = ''
    const stdoutLineParser = createLineParser(options.onStdoutLine)
    const stderrLineParser = createLineParser(options.onStderrLine)

    child.stdout.on('data', (chunk) => {
      const text = chunk.toString()
      stdout += text
      stdoutLineParser.push(text)
    })

    child.stderr.on('data', (chunk) => {
      const text = chunk.toString()
      stderr += text
      stderrLineParser.push(text)
    })

    child.on('error', (error) => {
      reject(new Error(`无法启动进程 ${command}：${error.message}`))
    })

    child.on('close', (code) => {
      stdoutLineParser.flush()
      stderrLineParser.flush()
      resolve({ code, stdout, stderr })
    })
  })

const getPackagedPythonCandidates = (): PythonCandidate[] => {
  const candidates: PythonCandidate[] = []

  const bundled = getBundledPythonPath()
  if (bundled && fs.existsSync(bundled)) {
    candidates.push({ command: bundled, preArgs: [], bundled: true })
  }

  if (process.platform === 'win32') {
    candidates.push({ command: 'python', preArgs: [] })
    candidates.push({ command: 'py', preArgs: ['-3'] })
  } else {
    candidates.push({ command: 'python3', preArgs: [] })
    candidates.push({ command: 'python', preArgs: [] })
  }

  return candidates
}

const findAvailablePython = async (candidates: PythonCandidate[], cwd: string): Promise<PythonCandidate | null> => {
  for (const candidate of candidates) {
    try {
      const result = await runProcess(candidate.command, [...candidate.preArgs, '--version'], cwd)
      if (result.code === 0) {
        return candidate
      }
    } catch {
      // Continue to the next candidate.
    }
  }

  return null
}

const resolvePythonCommand = async (): Promise<PythonRuntime> => {
  if (!isPackaged) {
    return {
      command: 'python',
      preArgs: [],
      argsPrefix: ['-m', 'src.app_api'],
      cwd: repoRoot,
    }
  }

  const bundledPython = getBundledPythonPath()
  const bundledFfmpeg = getBundledFfmpegPath()
  const packagedRoot = bundledPython ? path.dirname(bundledPython) : path.join(process.resourcesPath, 'python-embed', 'win-py')
  const backendEntry = path.join(process.resourcesPath, 'backend', 'entry.py')
  // 配置单一来源: resources/python/config.yaml (构建时由仓库 config.yaml 同步);
  // 兜底用 python-embed/win-py/config.yaml
  let packagedConfigPath = path.join(process.resourcesPath, 'python', 'config.yaml')
  if (!fs.existsSync(packagedConfigPath)) {
    packagedConfigPath = path.join(packagedRoot, 'config.yaml')
  }
  const workspace = 'D:\\篮球剪辑\\02_剪辑成片'
  const runsDirectory = fs.existsSync(workspace) ? path.join(workspace, '.剪辑记录')
    : path.join(app.getPath('userData'), 'analysis_runs')
  const packagedRequirementsPath = path.join(packagedRoot, 'requirements.txt')
  const cwd = fs.existsSync(packagedRoot) ? packagedRoot : process.resourcesPath
  const availablePython = await findAvailablePython(getPackagedPythonCandidates(), cwd)

  if (!availablePython) {
    throw new Error('未找到可用的 Python 解释器。请重新安装本应用。')
  }

  const envOverride: NodeJS.ProcessEnv = { ...process.env }
  if (bundledFfmpeg) {
    const ffmpegDir = path.dirname(bundledFfmpeg)
    envOverride.PATH = ffmpegDir + path.delimiter + (envOverride.PATH ?? '')
  }

  if (availablePython.bundled) {
    const pythonHome = path.dirname(availablePython.command)
    envOverride.PYTHONHOME = pythonHome
    envOverride.PYTHONPATH = path.join(pythonHome, 'Lib', 'site-packages') + path.delimiter + (envOverride.PYTHONPATH ?? '')
  }

  return {
    command: availablePython.command,
    preArgs: availablePython.preArgs,
    argsPrefix: [backendEntry, '--config', packagedConfigPath, '--runs-dir', runsDirectory],
    cwd,
    requirementsPath: packagedRequirementsPath,
    pythonHome: availablePython.bundled ? path.dirname(availablePython.command) : undefined,
    bundled: availablePython.bundled,
    ...{ _envOverride: envOverride } as object,
  } as PythonRuntime
}

const getMissingModules = async (runtime: PythonRuntime): Promise<string[]> => {
  const probeScript = [
    'import importlib.util',
    `modules = ${JSON.stringify(requiredModules)}`,
    'missing = [m for m in modules if importlib.util.find_spec(m) is None]',
    'print(",".join(missing))',
    'raise SystemExit(1 if missing else 0)',
  ].join('; ')

  const result = await runProcess(
    runtime.command,
    [...runtime.preArgs, '-c', probeScript],
    runtime.cwd,
    (runtime as unknown as { _envOverride?: NodeJS.ProcessEnv })._envOverride ?? process.env,
  )

  if (result.code === 0) {
    return []
  }

  return result.stdout
    .trim()
    .split(',')
    .map((value) => value.trim())
    .filter(Boolean)
}

const ensurePipAvailable = async (runtime: PythonRuntime): Promise<void> => {
  const env = (runtime as unknown as { _envOverride?: NodeJS.ProcessEnv })._envOverride ?? process.env
  const pipVersionResult = await runProcess(
    runtime.command,
    [...runtime.preArgs, '-m', 'pip', '--version'],
    runtime.cwd,
    env,
  )

  if (pipVersionResult.code === 0) {
    return
  }

  // Bundled embeddable python does not include pip. Try bundled get-pip.py first.
  if (runtime.pythonHome) {
    const bundledGetPip = path.join(runtime.pythonHome, 'get-pip.py')
    if (fs.existsSync(bundledGetPip)) {
      const getPipResult = await runProcess(
        runtime.command,
        [...runtime.preArgs, bundledGetPip, '--no-warn-script-location'],
        runtime.pythonHome,
        env,
      )

      if (getPipResult.code === 0) {
        return
      }
    }
  }

  const ensurePipResult = await runProcess(
    runtime.command,
    [...runtime.preArgs, '-m', 'ensurepip', '--upgrade'],
    runtime.cwd,
    env,
  )

  if (ensurePipResult.code !== 0) {
    const detail = (ensurePipResult.stderr || ensurePipResult.stdout).trim()
    throw new Error(`Python 缺少 pip，且自动修复失败。${detail ? ` 详情：${detail}` : ''}`)
  }
}

const ensurePackagedDependencies = async (runtime: PythonRuntime): Promise<void> => {
  if (!isPackaged || pythonBootstrapDone) {
    return
  }

  if (!runtime.requirementsPath || !fs.existsSync(runtime.requirementsPath)) {
    throw new Error('打包资源中缺少 requirements.txt，无法自动安装 Python 依赖。')
  }

  if (!pythonBootstrapPromise) {
    pythonBootstrapPromise = (async () => {
      const missingModules = await getMissingModules(runtime)
      if (missingModules.length === 0) {
        pythonBootstrapDone = true
        return
      }

      await ensurePipAvailable(runtime)

      const env = (runtime as unknown as { _envOverride?: NodeJS.ProcessEnv })._envOverride ?? process.env
      const installResult = await runProcess(
        runtime.command,
        [...runtime.preArgs, '-m', 'pip', 'install', '-r', runtime.requirementsPath as string],
        runtime.cwd,
        {
          ...env,
          PIP_DISABLE_PIP_VERSION_CHECK: '1',
        },
      )

      if (installResult.code !== 0) {
        const detail = (installResult.stderr || installResult.stdout).trim()
        throw new Error(
          `自动安装 Python 依赖失败。${detail ? `\n${detail}` : ''}`,
        )
      }

      const missingAfterInstall = await getMissingModules(runtime)
      if (missingAfterInstall.length > 0) {
        throw new Error(`Python 依赖仍缺失：${missingAfterInstall.join(', ')}`)
      }

      pythonBootstrapDone = true
    })()
  }

  try {
    await pythonBootstrapPromise
  } catch (error) {
    pythonBootstrapPromise = null
    throw error
  }
}

const runPythonCommand = async (args: string[], options: RunProcessOptions = {}) => {
  const runtime = await resolvePythonCommand()

  try {
    await ensurePackagedDependencies(runtime)
  } catch (error) {
    throw error instanceof Error ? error : new Error('自动安装 Python 依赖失败')
  }

  const envOverride = (runtime as unknown as { _envOverride?: NodeJS.ProcessEnv })._envOverride ?? process.env

  const result = await runProcess(
    runtime.command,
    [...runtime.preArgs, ...runtime.argsPrefix, ...args],
    runtime.cwd,
    envOverride,
    options,
  )

  try {
    return parsePythonCommandResult(result)
  } catch (error) {
    throw error instanceof Error ? error : new Error(result.stderr || `Python command failed with code ${result.code}`)
  }
}


const createWindow = () => {
  const window = new BrowserWindow({
    width: 1280,
    height: 860,
    autoHideMenuBar: true,
    backgroundColor: '#101415',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  })

  if (app.isPackaged) {
    void window.loadFile(rendererDistPath)
    return
  }

  void window.loadURL('http://localhost:5173')
}

app.whenReady().then(() => {
  registerMediaProtocol()
  ipcMain.handle('healthcheck', async () => runPythonCommand(['healthcheck']))
  ipcMain.handle(
    'start-analysis',
    async (event, videoPath: string, outputDir: string, options?: { sensitivity?: string }) => {
      event.sender.send('analysis-progress', {
        phase: '准备启动',
        current: 0,
        total: 1,
        progress: 1,
        status: 'running',
      } satisfies AnalysisProgressPayload)

      const sensitivity = options && typeof options.sensitivity === 'string' ? options.sensitivity : ''
      const extraArgs = sensitivity ? ['--sensitivity', sensitivity] : []

      try {
        const summary = await runPythonCommand(
          ['start-analysis', '--video-path', videoPath, '--output-dir', outputDir, '--skip-player-tracking', ...extraArgs],
          {
            onStdoutLine: (line) => {
              const progressPayload = parseProgressLine(line)
              if (!progressPayload) {
                return
              }
              event.sender.send('analysis-progress', progressPayload)
            },
          },
        )

      event.sender.send('analysis-progress', {
        phase: '完成',
        current: 1,
        total: 1,
        progress: 100,
        status: 'completed',
      } satisfies AnalysisProgressPayload)

      return summary
    } catch (error) {
      event.sender.send('analysis-progress', {
        phase: '分析失败',
        current: 0,
        total: 1,
        progress: 0,
        status: 'failed',
      } satisfies AnalysisProgressPayload)
      throw error
    }
  })
  ipcMain.handle('rename-cluster', async (_event, runId: string, clusterId: string, displayName: string) =>
    runPythonCommand([
      'rename-cluster',
      '--run-id',
      runId,
      '--cluster-id',
      clusterId,
      '--display-name',
      displayName,
    ]),
  )
  ipcMain.handle('export-cluster', async (_event, runId: string, clusterId: string, destinationDir: string) =>
    runPythonCommand([
      'export-cluster',
      '--run-id',
      runId,
      '--cluster-id',
      clusterId,
      '--destination-dir',
      destinationDir,
    ]),
  )
  ipcMain.handle('export-selection', async (_event, runId: string, ids: string[]) => {
    if (!Array.isArray(ids) || !ids.length || !ids.every(id => /^clip-\d+$/.test(id))) {
      throw new Error('请选择要导出的片段')
    }
    return runPythonCommand(['export-selection', '--run-id', runId, ...ids.flatMap(id => ['--clip-id', id])])
  })
  ipcMain.handle('list-runs', async () => runPythonCommand(['list-runs']))
  ipcMain.handle('prepare-video', async (_event, videoPath: string) => {
    return runPythonCommand(['prepare-video', '--video-path', videoPath])
  })
  ipcMain.handle('save-pending-roi', async (_event, videoPath: string, roi: string) => {
    return runPythonCommand(['save-pending-roi', '--video-path', videoPath, '--roi', roi])
  })
  ipcMain.handle('clear-video-roi', async (_event, videoPath: string) => {
    return runPythonCommand(['clear-video-roi', '--video-path', videoPath])
  })
  ipcMain.handle('choose-directory', async () => {
    const response = await dialog.showOpenDialog({
      properties: ['openDirectory', 'createDirectory'],
    })
    if (response.canceled || response.filePaths.length === 0) {
      return null
    }
    return response.filePaths[0]
  })
  ipcMain.handle('choose-video', async () => {
    const response = await dialog.showOpenDialog({
      properties: ['openFile'],
      filters: [
        {
          name: 'Videos',
          extensions: ['mp4', 'mov', 'avi', 'mkv', 'webm'],
        },
      ],
    })
    if (response.canceled || response.filePaths.length === 0) {
      return null
    }
    return response.filePaths[0]
  })
  ipcMain.handle('open-path', async (_event, targetPath: string) => {
    const error = await shell.openPath(targetPath)
    if (error) throw new Error(error)
  })
  createWindow()
})
