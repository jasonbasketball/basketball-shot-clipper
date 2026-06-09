import { describe, expect, test } from 'vitest'
import { extractJsonPayload, parsePythonCommandResult, unwrapPythonResponse } from '../pythonApiProtocol'


describe('pythonApiProtocol', () => {
  test('extracts the last JSON object from noisy stdout', () => {
    const payload = extractJsonPayload('warming up bridge\n{"ok":true,"value":1}\n')

    expect(payload).toEqual({ ok: true, value: 1 })
  })

  test('throws the structured backend error message', () => {
    expect(() =>
      unwrapPythonResponse({
        ok: false,
        error: {
          code: 'run_not_found',
          message: "Analysis run 'missing-run' was not found.",
        },
      }),
    ).toThrowError("Analysis run 'missing-run' was not found.")
  })

  test('prefers structured JSON error output on non-zero exit', () => {
    expect(() =>
      parsePythonCommandResult({
        code: 1,
        stdout: '{"ok":false,"error":{"code":"run_not_found","message":"Analysis run \'missing-run\' was not found."}}\n',
        stderr: 'Traceback noise',
      }),
    ).toThrowError("Analysis run 'missing-run' was not found.")
  })

  test('throws stderr when non-zero exit has no json payload', () => {
    expect(() =>
      parsePythonCommandResult({
        code: 1,
        stdout: '',
        stderr: 'python: command not found',
      }),
    ).toThrowError('python: command not found')
  })

  test('uses the last stderr line for traceback errors', () => {
    expect(() =>
      parsePythonCommandResult({
        code: 1,
        stdout: '',
        stderr: 'Traceback (most recent call last):\n...\nModuleNotFoundError: No module named \'cv2\'',
      }),
    ).toThrowError("ModuleNotFoundError: No module named 'cv2'")
  })

  test('throws explicit error when success exit returns empty output', () => {
    expect(() =>
      parsePythonCommandResult({
        code: 0,
        stdout: '',
        stderr: '',
      }),
    ).toThrowError('Python command returned empty output')
  })
})
