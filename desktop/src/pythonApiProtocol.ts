type PythonErrorPayload = {
  code?: string
  message?: string
}

type PythonEnvelope = {
  ok?: boolean
  error?: PythonErrorPayload
}

const isObject = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === 'object'

const getLastNonEmptyLine = (value: string): string => {
  const lines = value
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)

  return lines.length > 0 ? lines[lines.length - 1] : value.trim()
}

const tryParseJson = (value: string): unknown | undefined => {
  try {
    return JSON.parse(value)
  } catch {
    return undefined
  }
}

export const extractJsonPayload = (stdout: string): unknown => {
  const trimmed = stdout.trim()
  if (!trimmed) {
    return null
  }

  const directPayload = tryParseJson(trimmed)
  if (directPayload !== undefined) {
    return directPayload
  }

  const lines = trimmed
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)

  for (let index = lines.length - 1; index >= 0; index -= 1) {
    const payload = tryParseJson(lines[index])
    if (payload !== undefined) {
      return payload
    }
  }

  throw new Error('Python command did not return valid JSON output')
}

export const unwrapPythonResponse = <T>(payload: T): T => {
  if (!payload || typeof payload !== 'object') {
    return payload
  }

  const envelope = payload as PythonEnvelope
  if (envelope.ok === false && envelope.error) {
    throw new Error(envelope.error.message || 'Python command failed')
  }

  return payload
}

export const parsePythonCommandResult = <T>(result: { code: number | null; stdout: string; stderr: string }): T => {
  const payload = extractJsonPayload(result.stdout)

  if (result.code !== 0) {
    if (isObject(payload)) {
      return unwrapPythonResponse(payload as T)
    }

    const stderrMessage = result.stderr.trim()
    if (stderrMessage) {
      throw new Error(getLastNonEmptyLine(stderrMessage))
    }

    throw new Error(`Python command failed with code ${result.code ?? 'unknown'}`)
  }

  if (payload === null || payload === undefined) {
    throw new Error('Python command returned empty output')
  }

  return unwrapPythonResponse(payload as T)
}
