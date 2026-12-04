import { describe, expect, it } from 'bun:test'
import {
  analyzeCodexRequest,
  applyCodexAnchor
} from '../src/codex-parser.js'
import { extractEventsFromObservePayload } from '../src/session-wire-mapper.js'
import { extractCompactObserveSnapshot } from '../src/wire-utils.js'

function makeCodexBody(
  input: Array<Record<string, unknown>>,
  overrides: Record<string, unknown> = {}
): Record<string, unknown> {
  return {
    model: 'gpt-5.3-codex',
    stream: true,
    store: false,
    prompt_cache_key: 'sess-cx-1',
    instructions: 'You are Codex.',
    tools: [{ type: 'function', name: 'shell' }],
    text: { format: { type: 'text' } },
    input,
    ...overrides
  }
}

const baseHeaders: Record<string, string> = {
  'session-id': 'sess-cx-1',
  'x-codex-turn-metadata': JSON.stringify({ request_kind: 'turn', agent_name: '/root' })
}

describe('codex-parser.ts — Codex /codex/responses & /compact analysis & in-place mutation', () => {
  it('rejects subagents, non-turn metadata, malformed metadata, invalid paths, and non-text output formats', () => {
    const body = makeCodexBody([
      {
        type: 'message',
        role: 'user',
        content: [{ type: 'input_text', text: 'Inspect config' }]
      }
    ])

    expect(
      analyzeCodexRequest({ path: '/v1/responses', headers: baseHeaders, body }).kind
    ).toBe('noop')

    expect(
      analyzeCodexRequest({
        path: '/codex/responses',
        headers: { ...baseHeaders, 'x-openai-subagent': 'explorer' },
        body
      }).kind
    ).toBe('noop')

    expect(
      analyzeCodexRequest({
        path: '/codex/responses',
        headers: {
          'session-id': 'sess-cx-1',
          'x-codex-turn-metadata': JSON.stringify({ request_kind: 'turn', agent_name: '/root/explorer' })
        },
        body
      }).kind
    ).toBe('noop')

    expect(
      analyzeCodexRequest({
        path: '/codex/responses',
        headers: {
          'session-id': 'sess-cx-1',
          'x-codex-turn-metadata': JSON.stringify({ request_kind: 'title', agent_name: '/root' })
        },
        body
      }).kind
    ).toBe('noop')

    expect(
      analyzeCodexRequest({
        path: '/codex/responses',
        headers: { 'session-id': 'sess-cx-1', 'x-codex-turn-metadata': '{bad' },
        body
      }).kind
    ).toBe('noop')

    expect(
      analyzeCodexRequest({
        path: '/codex/responses',
        headers: { 'session-id': 'sess-cx-1' },
        body
      }).kind
    ).toBe('noop')

    for (const fmt of ['json_schema', 'json_object']) {
      expect(
        analyzeCodexRequest({
          path: '/codex/responses',
          headers: baseHeaders,
          body: makeCodexBody([{ type: 'message', role: 'user', content: 'Hi' }], {
            text: { format: { type: fmt } }
          })
        }).kind
      ).toBe('noop')
    }
  })

  it('detects /codex/responses/compact and request_kind=compact as compaction', () => {
    const body = makeCodexBody([
      { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Compact.' }] }
    ])

    const byPath = analyzeCodexRequest({
      path: '/codex/responses/compact',
      headers: baseHeaders,
      body
    })
    expect(byPath.eligible).toBe(true)
    expect(byPath.kind).toBe('compaction')
    expect(byPath.isCompactionRequest).toBe(true)

    const byMeta = analyzeCodexRequest({
      path: '/codex/responses',
      headers: {
        'session-id': 'sess-cx-1',
        'x-codex-turn-metadata': JSON.stringify({ request_kind: 'compact', agent_name: '/root' })
      },
      body
    })
    expect(byMeta.eligible).toBe(true)
    expect(byMeta.kind).toBe('compaction')
    expect(byMeta.isCompactionRequest).toBe(true)
  })

  it('resolves session ID in priority order (session-id -> thread-id -> prompt_cache_key) and detects previous_response_id delta mode', () => {
    const body = makeCodexBody(
      [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Run check' }] }],
      { prompt_cache_key: 'cache-key-sess', previous_response_id: 'resp_prev_123' }
    )

    const fromThread = analyzeCodexRequest({
      path: '/codex/responses',
      headers: {
        'thread-id': 'thread-sess-2',
        'x-codex-turn-metadata': JSON.stringify({ request_kind: 'turn', agent_name: '/root' })
      },
      body
    })
    expect(fromThread.sessionId).toBe('thread-sess-2')
    expect(fromThread.isDeltaMode).toBe(true)

    const fromCacheKey = analyzeCodexRequest({
      path: '/codex/responses',
      headers: {
        'x-codex-turn-metadata': JSON.stringify({ request_kind: 'turn', agent_name: '/root' })
      },
      body: makeCodexBody(
        [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Run check' }] }],
        { prompt_cache_key: 'cache-key-sess' }
      )
    })
    expect(fromCacheKey.sessionId).toBe('cache-key-sess')
    expect(fromCacheKey.isDeltaMode).toBe(false)
  })

  it('extracts <environment_context><cwd>, strips machine tags, and classifies prompts, failures, and replay items', () => {
    // 1. Tag-only <environment_context>, agent_message, reasoning, input_image -> replay
    const envOnly = makeCodexBody([
      {
        type: 'message',
        role: 'user',
        content: [{ type: 'input_text', text: '<environment_context>\n  <cwd>/Users/alice/work/varde</cwd>\n</environment_context>' }]
      }
    ])
    const resEnvOnly = analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: envOnly })
    expect(resEnvOnly.eligible).toBe(true)
    expect(resEnvOnly.kind).toBe('replay')
    expect(resEnvOnly.cwd).toBe('/Users/alice/work/varde')
    expect(resEnvOnly.portableProject.project).toBe('repo:varde')
    expect(resEnvOnly.anchorsInRequest).toEqual([])

    const imageOnly = makeCodexBody([
      {
        type: 'message',
        role: 'user',
        content: [{ type: 'input_image', image_url: 'https://example.com/a.png' }]
      }
    ])
    expect(analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: imageOnly }).kind).toBe('replay')

    const agentMsg = makeCodexBody([{ type: 'agent_message', content: 'Thinking...' }])
    expect(analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: agentMsg }).kind).toBe('replay')

    // 2. function_call_output with Exit code: 2 -> failure; Exit code: 0 -> replay
    const failedShell = makeCodexBody([
      {
        type: 'message',
        role: 'user',
        content: [{ type: 'input_text', text: '<environment_context><cwd>/home/tom/varde</cwd></environment_context>' }]
      },
      {
        type: 'function_call',
        call_id: 'call_sh_1',
        name: 'shell',
        arguments: JSON.stringify({ command: ['bun', 'test'] })
      },
      {
        type: 'function_call_output',
        call_id: 'call_sh_1',
        output: 'Exit code: 2\nerror: test failed'
      }
    ])
    const resFail1 = analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: failedShell })
    expect(resFail1.kind).toBe('failure')
    expect(resFail1.failure?.toolUseId).toBe('call_sh_1')
    expect(resFail1.failure?.toolName).toBe('shell')
    expect(resFail1.failure?.command).toBe('bun test')

    // custom_tool_call_output with {"exit_code":127} for exec_command
    const failedCustom = makeCodexBody([
      {
        type: 'custom_tool_call',
        call_id: 'call_exec_1',
        name: 'exec_command',
        input: JSON.stringify({ cmd: 'missing-bin --help' })
      },
      {
        type: 'custom_tool_call_output',
        call_id: 'call_exec_1',
        output: '{"exit_code":127,"stderr":"command not found"}'
      }
    ])
    const resFail2 = analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: failedCustom })
    expect(resFail2.kind).toBe('failure')
    expect(resFail2.failure?.command).toBe('missing-bin --help')

    // Exit code: 0 -> replay (NOT failure)
    const okShell = makeCodexBody([
      { type: 'function_call', call_id: 'call_ok_1', name: 'shell_command', arguments: '{"command":"ls"}' },
      { type: 'function_call_output', call_id: 'call_ok_1', output: 'Exit code: 0\nfile.ts' }
    ])
    expect(analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: okShell }).kind).toBe('replay')

    // Non-shell tool error -> replay
    const failedNonShell = makeCodexBody([
      { type: 'function_call', call_id: 'call_read_1', name: 'read_file', arguments: '{"path":"a.ts"}' },
      { type: 'function_call_output', call_id: 'call_read_1', is_error: true, output: 'Not found' }
    ])
    expect(analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: failedNonShell }).kind).toBe('replay')
  })

  it('injects and replays purely in-place with 0 extra items/parts and untouched instructions/tools/prompt_cache_key', () => {
    const body = makeCodexBody([
      {
        type: 'message',
        role: 'user',
        content: [{ type: 'input_text', text: '<environment_context><cwd>/srv/varde</cwd></environment_context>' }]
      },
      {
        type: 'message',
        role: 'user',
        content: [{ type: 'input_text', text: 'How does replay work?' }]
      },
      { type: 'agent_message', content: 'It uses anchors.' },
      {
        type: 'message',
        role: 'user',
        content: [{ type: 'input_text', text: 'How does replay work?' }]
      }
    ])

    const analysis = analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body })
    expect(analysis.kind).toBe('prompt')
    expect(analysis.prompt?.occurrenceIdx).toBe(1)
    expect(analysis.prompt?.turns).toEqual([{ user: 'How does replay work?', assistant: 'It uses anchors.' }])
    expect(analysis.anchorsInRequest).toHaveLength(2)

    const injected = applyCodexAnchor(
      body,
      {
        anchorKey: analysis.prompt!.anchorKey,
        occurrenceIdx: 1
      },
      '<prior-knowledge>\nFACT\n</prior-knowledge>',
      analysis.anchorTargets
    )
    expect(injected).toBe(true)

    // Omitting anchorTargets returns false cleanly (dead fallback scanner removed)
    expect(
      applyCodexAnchor(
        body,
        {
          anchorKey: analysis.anchorsInRequest[0]!.anchorKey,
          occurrenceIdx: 0
        },
        '<prior-knowledge>\nNO_FALLBACK\n</prior-knowledge>'
      )
    ).toBe(false)

    const input = body.input as Array<Record<string, unknown>>
    expect(input).toHaveLength(4)
    expect((input[1]!.content as Array<Record<string, unknown>>)[0]!.text).toBe('How does replay work?')
    expect((input[3]!.content as Array<Record<string, unknown>>)[0]!.text).toContain('FACT')
    expect(body.instructions).toBe('You are Codex.')
    expect(body.prompt_cache_key).toBe('sess-cx-1')
    expect(body.tools).toEqual([{ type: 'function', name: 'shell' }])

    // Replay occurrence 0 via single-pass anchorTargets
    const replayed0 = applyCodexAnchor(
      body,
      {
        anchorKey: analysis.anchorsInRequest[0]!.anchorKey,
        occurrenceIdx: 0
      },
      '<prior-knowledge>\nTURN0\n</prior-knowledge>',
      analysis.anchorTargets
    )
    expect(replayed0).toBe(true)
    expect((input[1]!.content as Array<Record<string, unknown>>)[0]!.text).toContain('TURN0')
  })

  it('detects failed shell output across parallel trailing tool outputs, keeps unclosed tags in prose, and handles empty param sessionId', () => {
    // 1. Parallel tool outputs: failed shell followed by succeeding read_file still classifies as failure
    const parallelBody = makeCodexBody([
      {
        type: 'message',
        role: 'user',
        content: [{ type: 'input_text', text: '<environment_context><cwd>/srv/varde</cwd></environment_context>' }]
      },
      { type: 'function_call', call_id: 'call_sh_fail', name: 'shell_command', arguments: '{"command":"bun test"}' },
      { type: 'function_call', call_id: 'call_read_ok', name: 'read_file', arguments: '{"path":"a.ts"}' },
      { type: 'function_call_output', call_id: 'call_sh_fail', output: 'Exit code: 1\nSQLITE_BUSY: database is locked' },
      { type: 'function_call_output', call_id: 'call_read_ok', output: 'export const x = 1' }
    ])
    const parallelRes = analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: parallelBody })
    expect(parallelRes.kind).toBe('failure')
    expect(parallelRes.failure?.toolUseId).toBe('call_sh_fail')
    expect(parallelRes.failure?.toolName).toBe('shell_command')
    expect(parallelRes.failure?.command).toBe('bun test')

    // Injecting via single-pass anchorTargets mutates call_sh_fail (not call_read_ok)
    expect(
      applyCodexAnchor(
        parallelBody,
        {
          anchorKey: parallelRes.failure!.anchorKey,
          occurrenceIdx: 0
        },
        '<known-failure-matches>\nWAL_FIX\n</known-failure-matches>',
        parallelRes.anchorTargets
      )
    ).toBe(true)
    const pInput = parallelBody.input as Array<{ output?: string }>
    expect(pInput[3]!.output).toContain('WAL_FIX')
    expect(pInput[4]!.output).toBe('export const x = 1')

    // 2. Non-contiguous earlier failure (before an assistant turn) must NOT trigger failure on a later ok output
    const nonContiguousBody = makeCodexBody([
      { type: 'function_call', call_id: 'call_old_fail', name: 'shell', arguments: '{"command":"false"}' },
      { type: 'function_call_output', call_id: 'call_old_fail', output: 'Exit code: 1\nfailed earlier' },
      { type: 'agent_message', content: 'Retrying another tool.' },
      { type: 'function_call', call_id: 'call_new_ok', name: 'read_file', arguments: '{"path":"b.ts"}' },
      { type: 'function_call_output', call_id: 'call_new_ok', output: 'ok' }
    ])
    expect(
      analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: nonContiguousBody }).kind
    ).toBe('replay')

    // 3. Unclosed tag mention in user prose is preserved, and empty param sessionId falls back to wire sessionId
    const proseBody = makeCodexBody([
      {
        type: 'message',
        role: 'user',
        content: [{ type: 'input_text', text: 'Why does <environment_context> appear in rollout logs?' }]
      }
    ])
    const proseRes = analyzeCodexRequest({
      path: '/codex/responses',
      headers: baseHeaders,
      body: proseBody,
      sessionId: ''
    })
    expect(proseRes.eligible).toBe(true)
    expect(proseRes.sessionId).toBe('sess-cx-1')
    expect(proseRes.kind).toBe('prompt')
    expect(proseRes.prompt?.cleanText).toBe('Why does <environment_context> appear in rollout logs?')
  })

  it('populates sessionId and anchorTargets on compaction, subagent, and non-turn requests for prompt-cache replay, and builds compact snapshots', () => {
    const bigBase64 = 'B'.repeat(1024)
    const body = makeCodexBody(
      [
        {
          type: 'message',
          role: 'user',
          content: [{ type: 'input_text', text: '<environment_context><cwd>/srv/varde</cwd></environment_context>' }]
        },
        {
          type: 'message',
          role: 'user',
          content: [
            { type: 'input_image', image_url: `data:image/png;base64,${bigBase64}` },
            { type: 'input_text', text: 'Investigate flaky test' }
          ]
        },
        { type: 'reasoning', summary: [{ text: 'hidden reasoning' }] },
        { type: 'function_call', call_id: 'c_1', name: 'shell', arguments: '{"command":"bun test"}' },
        { type: 'function_call_output', call_id: 'c_1', output: 'ok' }
      ],
      { previous_response_id: 'resp_prev_9' }
    )

    // Subagent carrying parent history still gets sessionId + anchorTargets for replay
    const sub = analyzeCodexRequest({
      path: '/codex/responses',
      headers: { ...baseHeaders, 'x-openai-subagent': 'explorer' },
      body
    })
    expect(sub.eligible).toBe(false)
    expect(sub.kind).toBe('noop')
    expect(sub.sessionId).toBe('sess-cx-1')
    expect(sub.anchorsInRequest).toHaveLength(2)
    expect(sub.anchorTargets?.size).toBe(2)

    // Compaction request retains all history anchors
    const compact = analyzeCodexRequest({
      path: '/codex/responses/compact',
      headers: baseHeaders,
      body
    })
    expect(compact.eligible).toBe(true)
    expect(compact.kind).toBe('compaction')
    expect(compact.anchorsInRequest).toHaveLength(2)
    expect(compact.anchorTargets?.size).toBe(2)

    // Compact observe snapshot strips images, reasoning, tools, and instructions
    const snap = extractCompactObserveSnapshot(compact, body, '/codex/responses/compact')
    expect(snap).not.toBeNull()
    expect(snap!.provider).toBe('openai')
    expect(snap!.path).toBe('/codex/responses/compact')
    expect(snap!.sessionId).toBe('sess-cx-1')
    expect(snap!.cwd).toBe('/srv/varde')
    expect(snap!.portableProject.project).toBe('repo:varde')
    expect(snap!.isDeltaMode).toBe(true)
    expect(snap!.requestBody.previous_response_id).toBe('resp_prev_9')
    expect('tools' in snap!.requestBody).toBe(false)
    expect('instructions' in snap!.requestBody).toBe(false)
    const serialized = JSON.stringify(snap!.requestBody)
    expect(serialized).not.toContain(bigBase64)
    expect(serialized).not.toContain('hidden reasoning')
    expect(serialized).toContain('Investigate flaky test')
    expect(serialized).toContain('bun test')
  })

  it('ignores nested exit_code/Exit code inside successful Codex JS exec runs while preserving real shell/JSON failures', () => {
    const jsExecOk = makeCodexBody([
      {
        type: 'custom_tool_call',
        call_id: 'call_js_1',
        name: 'exec',
        input: 'const r = await Promise.allSettled([tools.write_stdin({ session_id: 1, chars: "" })]); text(r);'
      },
      {
        type: 'custom_tool_call_output',
        call_id: 'call_js_1',
        output: 'Script completed\nWall time 0.2 seconds\nOutput:\n[{"status":"fulfilled","value":{"exit_code":1,"output":"Exit code: 1\\nfail"}}]'
      }
    ])
    expect(analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: jsExecOk }).kind).toBe('replay')

    const headerZeroWithBodyExit = makeCodexBody([
      {
        type: 'function_call',
        call_id: 'call_sh_zero',
        name: 'shell_command',
        arguments: JSON.stringify({ command: 'cat test.log' })
      },
      {
        type: 'function_call_output',
        call_id: 'call_sh_zero',
        output: 'Chunk ID: abc\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\nExit code: 1\n"exit_code": 2'
      }
    ])
    expect(
      analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: headerZeroWithBodyExit }).kind
    ).toBe('replay')

    const realRunnerFail = makeCodexBody([
      {
        type: 'function_call',
        call_id: 'call_sh_nonzero',
        name: 'shell_command',
        arguments: JSON.stringify({ command: 'bun test' })
      },
      {
        type: 'function_call_output',
        call_id: 'call_sh_nonzero',
        output: 'Chunk ID: xyz\nWall time: 0.3 seconds\nProcess exited with code 1\nOutput:\nAssertionError'
      }
    ])
    expect(
      analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: realRunnerFail }).kind
    ).toBe('failure')

    const jsExecExplicitError = makeCodexBody([
      {
        type: 'custom_tool_call',
        call_id: 'call_js_err',
        name: 'exec',
        input: 'throw new Error("boom")'
      },
      {
        type: 'custom_tool_call_output',
        call_id: 'call_js_err',
        is_error: true,
        output: 'Script completed\nError: boom'
      }
    ])
    expect(
      analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: jsExecExplicitError }).kind
    ).toBe('failure')

    // Oversized 61k-char failing JSON envelope must preserve isError=true, middle diagnostics,
    // and final tail through extractCompactObserveSnapshot -> extractObserveEvents.
    const filler = 'routine stdout line without failures\n'.repeat(1_000)
    const bigFailJson = JSON.stringify({
      output: `HEAD_MARKER\n${filler}ERROR: EACCES permission denied on /run/varde.sock\n${filler}FINAL_TAIL_TOKEN`,
      exit_code: 1
    })
    expect(bigFailJson.length).toBeGreaterThan(60_000)
    const bigFailBody = makeCodexBody([
      {
        type: 'function_call',
        call_id: 'call_big_json_fail',
        name: 'shell_command',
        arguments: JSON.stringify({ command: 'check-daemon' })
      },
      {
        type: 'function_call_output',
        call_id: 'call_big_json_fail',
        output: bigFailJson
      }
    ])
    const analyzedBigFail = analyzeCodexRequest({ path: '/codex/responses', headers: baseHeaders, body: bigFailBody })
    expect(analyzedBigFail.kind).toBe('failure')
    const bigSnap = extractCompactObserveSnapshot(analyzedBigFail, bigFailBody, '/codex/responses')
    expect(bigSnap).not.toBeNull()
    const observed = extractEventsFromObservePayload(
      { provider: 'openai', path: '/codex/responses', sessionId: 'sess-cx-1', namespace: 'ns' },
      { existingEventCount: 0, nowMs: 1000, snapshot: bigSnap }
    )
    const toolRes = observed.events.find(e => e.type === 'tool_result')
    expect(toolRes?.type).toBe('tool_result')
    if (toolRes?.type === 'tool_result') {
      expect(toolRes.isError).toBe(true)
      expect(toolRes.outputText).toContain('HEAD_MARKER')
      expect(toolRes.outputText).toContain('EACCES permission denied')
      expect(toolRes.outputText).toContain('FINAL_TAIL_TOKEN')
      expect(toolRes.outputText).toContain('"exit_code":1')
    }
  })
})
