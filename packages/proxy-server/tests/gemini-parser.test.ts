import { describe, expect, it } from 'bun:test'
import { analyzeGeminiRequest } from '../src/gemini-parser.js'
import { extractHumanPromptPreview } from '../src/sqlite-analytics.js'
import { extractCompactObserveSnapshot } from '../src/wire-utils.js'
import {
  GEMINI_COMMAND,
  GEMINI_COMPACTION_PROMPT,
  GEMINI_CWD,
  GEMINI_PATH,
  GEMINI_PROJECT,
  GEMINI_SESSION,
  geminiBody,
  geminiCall,
  geminiResult,
  geminiUser
} from './gemini-fixture.js'

function analyze(body: Record<string, unknown>, sessionId?: string) {
  return analyzeGeminiRequest({ path: GEMINI_PATH, headers: {}, body, sessionId })
}

describe('Gemini Developer API wire adapter', () => {
  it('finds agy identity and cwd, strips wrappers, and anchors repeated human prompts by occurrence', () => {
    const human = 'Diagnose the SQLite WAL contention'
    const first = geminiUser(`${human}\n\n<prior-knowledge>old injection</prior-knowledge>`)
    const model = {
      role: 'model',
      parts: [
        { text: 'private reasoning', thought: true, thoughtSignature: 'signed-thought' },
        { text: 'Check the timeout first' },
        { inlineData: { mimeType: 'image/png', data: 'binary-data' } }
      ]
    }
    const wire = analyze(geminiBody([first, model, geminiUser(human)]))
    expect(wire).toMatchObject({
      provider: 'google',
      sessionId: GEMINI_SESSION,
      cwd: GEMINI_CWD,
      portableProject: { scope: 'project', project: GEMINI_PROJECT },
      kind: 'prompt',
      prompt: {
        cleanText: human,
        occurrenceIdx: 1,
        turns: [{ user: human, assistant: 'Check the timeout first' }]
      }
    })
    expect(wire.anchorsInRequest.map(a => a.anchorKey)).toEqual([
      wire.prompt!.anchorKey,
      wire.prompt!.anchorKey
    ])
    const body = geminiBody([first, model], { cwd: '' })
    expect(analyze(body).cwd).toBe('/mnt/Programming/fallback-repo')
    expect(analyze(body, 'another-session').sessionId).toBeNull()
    expect(analyzeGeminiRequest({ path: '/v1beta/models', headers: {}, body }).eligible).toBe(false)
  })

  it('leaves self and research subagents out of fresh retrieval despite their valid distinct IDs', () => {
    for (const sessionId of ['self-session', 'research-session']) {
      const body = geminiBody([
        { role: 'user', parts: [{ text: 'The following is a <SYSTEM_MESSAGE>Run the assignment</SYSTEM_MESSAGE>' }] },
        geminiUser('A later wrapped turn')
      ], { sessionId })
      expect(analyze(body)).toMatchObject({ kind: 'noop', eligible: false, sessionId, anchorsInRequest: [] })
    }
  })

  it('matches either result role to its prior call ID even when parallel same-name results arrive out of order', () => {
    for (const role of ['model', 'user']) {
      const body = geminiBody([
        geminiUser('Run the tests'),
        { role: 'model', parts: [geminiCall(GEMINI_COMMAND, 'test'), geminiCall('echo ok', 'echo')] },
        { role, parts: [geminiResult('Command exited with code 0.', 'echo')] },
        { role, parts: [geminiResult(undefined, 'test')] }
      ])
      expect(analyze(body)).toMatchObject({
        kind: 'failure',
        failure: { toolUseId: 'test', toolName: 'run_command', command: GEMINI_COMMAND, anchorKey: 'tool:test' }
      })
      expect(analyze(geminiBody([...body.contents, geminiUser('Read the output')])).kind).toBe('prompt')
    }
  })

  it('pairs one outstanding same-name call without IDs and skips all ambiguous parallel results', () => {
    const first = geminiUser('Run both commands')
    const single = { role: 'model', parts: [geminiCall()] }
    const parallel = { role: 'model', parts: [geminiCall(), geminiCall('echo unrelated')] }
    const failed = { role: 'model', parts: [geminiResult()] }
    const success = { role: 'model', parts: [geminiResult('Command exited with code 0.')] }
    const matched = analyze(geminiBody([first, single, failed]))
    expect(matched.failure?.command).toBe(GEMINI_COMMAND)
    expect(matched.failure?.anchorKey).toBe(analyze(geminiBody([first, single, failed])).failure?.anchorKey)
    expect(analyze(geminiBody([first, parallel, success, failed]))).toMatchObject({
      kind: 'replay', anchorsInRequest: [matched.anchorsInRequest[0]]
    })
    const identified = { role: 'model', parts: [geminiCall(undefined, 'known-id')] }
    const identifiedResult = { role: 'model', parts: [geminiResult(undefined, 'result-id')] }
    expect(analyze(geminiBody([first, identified, identifiedResult])).kind).toBe('replay')
    expect(analyze(geminiBody([first, single, identifiedResult])).failure?.toolUseId).toBe('result-id')
    expect(analyze(geminiBody([first, failed, single])).kind).toBe('replay')
    const later = { role: 'model', parts: [geminiCall('npm run build')] }
    expect(analyze(geminiBody([first, parallel, success, failed, later, failed])).failure?.command).toBe('npm run build')
  })

  it('recognizes explicit error fields and ignores successful or non-shell outputs', () => {
    const first = geminiUser('Run the tests')
    const call = { role: 'model', parts: [geminiCall(undefined, 'shell', 'bash')] }
    const result = {
      role: 'model',
      parts: [{ functionResponse: { name: 'bash', id: 'shell', response: { error: { message: 'EACCES' } } } }]
    }
    expect(analyze(geminiBody([first, call, result])).failure?.errorText).toContain('EACCES')
    expect(analyze(geminiBody([
      first,
      { role: 'model', parts: [geminiCall(undefined, 'read', 'read_file')] },
      { role: 'model', parts: [geminiResult(undefined, 'read', 'read_file')] }
    ])).kind).toBe('replay')
  })

  it('recognizes compaction requests and anchors repeated prompts under the new summary prefix', () => {
    const user = geminiUser('Explain the WAL configuration')
    const compact = { role: 'user', parts: [{ text: GEMINI_COMPACTION_PROMPT }] }
    const summary = { role: 'user', parts: [{ text: '<CONTEXT_SUMMARY>\nThe following is a summary.\n</CONTEXT_SUMMARY>' }] }
    const before = analyze(geminiBody([user, compact]))
    expect(before).toMatchObject({ kind: 'compaction', isCompactionRequest: true })
    expect(before.anchorsInRequest).toHaveLength(1)
    expect(before.prompt).toBeUndefined()
    const after = analyze(geminiBody([summary, user]))
    expect(after).toMatchObject({ kind: 'prompt', isPostCompaction: true, sessionId: before.sessionId })
    expect(after.anchorsInRequest[0]?.anchorKey).not.toBe(before.anchorsInRequest[0]?.anchorKey)
    expect(analyze(geminiBody([summary])).kind).toBe('replay')
  })

  it('keeps prompt previews and compact snapshots free of agy boilerplate, signatures and binary data', () => {
    const user = geminiUser('Inspect the SQLite locks')
    const system = 'The following is a <SYSTEM_MESSAGE>internal handoff</SYSTEM_MESSAGE>'
    const failure = { role: 'model', parts: [geminiResult()] }
    const body = geminiBody([
      user,
      {
        role: 'model',
        parts: [
          { ...geminiCall(), thoughtSignature: 'do-not-copy' },
          { thought: true, text: 'private reasoning' },
          { inlineData: { data: 'binary-data' } }
        ]
      },
      failure
    ])
    expect(extractHumanPromptPreview([system, ...user.parts.map(p => p.text)].join('\n'))).toBe('Inspect the SQLite locks')
    expect(extractHumanPromptPreview(system)).toBe('')
    expect(extractHumanPromptPreview(GEMINI_COMPACTION_PROMPT)).toBe('')
    const snapshot = extractCompactObserveSnapshot(analyze(body), body, GEMINI_PATH)!
    expect(snapshot).toMatchObject({ provider: 'google', cwd: GEMINI_CWD, sessionId: GEMINI_SESSION })
    const serialized = JSON.stringify(snapshot.requestBody)
    expect(serialized).toContain('SQLITE_BUSY')
    expect(serialized).not.toMatch(/USER_REQUEST|metadata text|settings text|functionDeclarations|do-not-copy|private reasoning|binary-data|systemInstruction/)
  })
})
