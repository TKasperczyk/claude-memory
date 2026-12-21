import { describe, expect, it } from 'bun:test'
import { parsePromptTooLong } from '@claude-memory/core'
import {
  CLAUDE_CODE_SYSTEM_PROMPT,
  EXTENDED_CACHE_TTL_BETA,
  createProxyOAuthLlmTransport
} from '../src/llm-transport.js'

describe('llm-transport.ts — Proxy OAuth LlmTransport', () => {
  it('sends OAuth internal headers, prepends CLAUDE_CODE_SYSTEM_PROMPT, capitalizes outbound OAuth tool names, and reverses them in JSON responses', async () => {
    let capturedUrl = ''
    let capturedHeaders: Record<string, string> = {}
    let capturedBody: Record<string, unknown> = {}

    const transport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081/',
      proxyApiKey: 'ap-secret-key-123',
      internalSecret: 'internal-shared-secret-456',
      fetchFn: async (input, init) => {
        capturedUrl = String(input)
        capturedHeaders = (init?.headers ?? {}) as Record<string, string>
        capturedBody = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
        return Response.json({
          id: 'msg_1',
          type: 'message',
          role: 'assistant',
          stop_reason: 'tool_use',
          content: [
            { type: 'text', text: 'Analyzing transcript...' },
            {
              type: 'tool_use',
              id: 'toolu_1',
              name: 'Emit_records',
              input: { records: [{ type: 'discovery', what: 'WAL mode' }] }
            }
          ],
          usage: {
            input_tokens: 120,
            output_tokens: 45,
            cache_creation_input_tokens: 80,
            cache_read_input_tokens: 20
          }
        })
      }
    })

    const res = await transport.complete({
      model: 'claude-sonnet-5-5',
      maxTokens: 2048,
      stream: true,
      system: [
        {
          text: 'You extract durable technical knowledge.',
          cacheControl: { type: 'ephemeral', ttl: '1h' }
        }
      ],
      messages: [{ role: 'user', content: 'Extract from this session' }],
      tools: [
        {
          name: 'emit_records',
          description: 'Emit records',
          input_schema: { type: 'object' }
        }
      ],
      toolChoice: { type: 'tool', name: 'emit_records' }
    })

    expect(capturedUrl).toBe('http://127.0.0.1:8081/v1/messages?beta=true')
    expect(capturedHeaders['authorization']).toBe('Bearer ap-secret-key-123')
    expect(capturedHeaders['x-ai-proxy-internal-memory']).toBe('1')
    expect(capturedHeaders['x-ai-proxy-internal-secret']).toBe('internal-shared-secret-456')
    expect(capturedHeaders['anthropic-version']).toBe('2023-06-01')
    expect(capturedHeaders['user-agent']).toContain('claude-cli/')
    expect(capturedHeaders['anthropic-beta']).toContain(EXTENDED_CACHE_TTL_BETA)

    expect(capturedBody.system).toEqual([
      { type: 'text', text: CLAUDE_CODE_SYSTEM_PROMPT },
      {
        type: 'text',
        text: 'You extract durable technical knowledge.',
        cache_control: { type: 'ephemeral', ttl: '1h' }
      }
    ])
    expect(capturedBody.tools).toEqual([
      { name: 'Emit_records', description: 'Emit records', input_schema: { type: 'object' } }
    ])
    expect(capturedBody.tool_choice).toEqual({ type: 'tool', name: 'Emit_records' })
    expect(capturedBody.thinking).toBeUndefined()
    expect(capturedBody.stream).toBe(true)

    expect(res.toolUse).toEqual({
      name: 'emit_records',
      input: { records: [{ type: 'discovery', what: 'WAL mode' }] }
    })
    expect(res.text).toBe('Analyzing transcript...')
    expect(res.stopReason).toBe('tool_use')
    expect(res.usage).toEqual({
      inputTokens: 120,
      outputTokens: 45,
      cacheCreationInputTokens: 80,
      cacheReadInputTokens: 20
    })
  })

  it('reverses capitalized OAuth tool names in SSE streams, preserves uppercase/mcp__ tools, and honors per-request timeoutMs', async () => {
    const encoder = new TextEncoder()
    let capturedBody: Record<string, unknown> = {}

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t1","name":"Emit_reranked_memories","input":{}}}\n\n'
          )
        )
        controller.enqueue(
          encoder.encode(
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"ids\\":[\\"m1\\"]}"}}\n\n'
          )
        )
        controller.enqueue(
          encoder.encode(
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":12}}\n\n'
          )
        )
        controller.close()
      }
    })

    const transport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key',
      timeoutMs: 5_000,
      fetchFn: async (_input, init) => {
        capturedBody = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
        return new Response(stream, {
          status: 200,
          headers: { 'content-type': 'text/event-stream' }
        })
      }
    })

    const sseRes = await transport.complete({
      model: 'claude-haiku-4-5',
      maxTokens: 512,
      stream: true,
      system: 'Rerank',
      messages: [{ role: 'user', content: 'candidates' }],
      tools: [
        { name: 'emit_reranked_memories', description: 'Rerank', input_schema: { type: 'object' } },
        { name: 'Read', description: 'Already uppercase', input_schema: { type: 'object' } },
        { name: 'mcp__memory__search', description: 'MCP tool', input_schema: { type: 'object' } }
      ],
      toolChoice: { type: 'tool', name: 'emit_reranked_memories' }
    })

    const sentTools = capturedBody.tools as Array<{ name: string }>
    expect(sentTools.map(t => t.name)).toEqual([
      'Emit_reranked_memories',
      'Read',
      'mcp__memory__search'
    ])
    expect(capturedBody.tool_choice).toEqual({ type: 'tool', name: 'Emit_reranked_memories' })
    expect(sseRes.toolUse).toEqual({
      name: 'emit_reranked_memories',
      input: { ids: ['m1'] }
    })

    // Per-request timeoutMs overrides config.timeoutMs
    const slowTransport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key',
      timeoutMs: 10_000,
      fetchFn: async (_input, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new Error('aborted')))
        })
    })

    await expect(
      slowTransport.complete({
        model: 'claude-haiku-4-5',
        maxTokens: 256,
        system: 'sys',
        messages: [{ role: 'user', content: 'fast timeout' }],
        timeoutMs: 30
      })
    ).rejects.toThrow(/timed out after 30ms/i)
  })

  it('applies default 1h cacheTtlOverride policy, supports 5m/null override, and avoids duplicating CLAUDE_CODE_SYSTEM_PROMPT', async () => {
    let capturedHeaders: Record<string, string> = {}
    let capturedBody: Record<string, unknown> = {}

    const makeTransport = (cacheTtlOverride?: '5m' | '1h' | null) =>
      createProxyOAuthLlmTransport({
        internalUrl: 'http://127.0.0.1:8081',
        proxyApiKey: 'ap-key',
        ...(cacheTtlOverride !== undefined ? { cacheTtlOverride } : {}),
        fetchFn: async (_input, init) => {
          capturedHeaders = (init?.headers ?? {}) as Record<string, string>
          capturedBody = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
          return Response.json({
            type: 'message',
            stop_reason: 'end_turn',
            content: [{ type: 'text', text: '{"shouldPromote":true}' }],
            usage: { input_tokens: 10, output_tokens: 5 }
          })
        }
      })

    // 1. Default transport policy ('1h') upgrades 5m ephemeral blocks to 1h and adds extended-cache-ttl beta
    const defaultRes = await makeTransport().complete({
      model: 'claude-haiku-4-5',
      maxTokens: 512,
      system: [
        { text: CLAUDE_CODE_SYSTEM_PROMPT },
        { text: 'Check promotion eligibility', cacheControl: { type: 'ephemeral' } }
      ],
      messages: [{ role: 'user', content: 'Record: ...' }]
    })
    expect(capturedHeaders['anthropic-beta']).toContain(EXTENDED_CACHE_TTL_BETA)
    expect(capturedHeaders['x-ai-proxy-internal-secret']).toBeUndefined()
    expect(capturedBody.system).toEqual([
      { type: 'text', text: CLAUDE_CODE_SYSTEM_PROMPT },
      { text: 'Check promotion eligibility', type: 'text', cache_control: { type: 'ephemeral', ttl: '1h' } }
    ])
    expect(defaultRes.text).toBe('{"shouldPromote":true}')
    expect(defaultRes.toolUse).toBeUndefined()

    // 2. Explicit '5m' policy forces 5m ephemeral cache_control and omits extended-cache-ttl beta
    await makeTransport('5m').complete({
      model: 'claude-haiku-4-5',
      maxTokens: 512,
      system: [
        { text: CLAUDE_CODE_SYSTEM_PROMPT },
        { text: 'Check promotion eligibility', cacheControl: { type: 'ephemeral', ttl: '1h' } }
      ],
      messages: [{ role: 'user', content: 'Record: ...' }]
    })
    expect(capturedHeaders['anthropic-beta']).not.toContain(EXTENDED_CACHE_TTL_BETA)
    expect(capturedBody.system).toEqual([
      { type: 'text', text: CLAUDE_CODE_SYSTEM_PROMPT },
      { text: 'Check promotion eligibility', type: 'text', cache_control: { type: 'ephemeral' } }
    ])

    // 3. Explicit null override preserves request block TTL (no extended beta for 5m block)
    await makeTransport(null).complete({
      model: 'claude-haiku-4-5',
      maxTokens: 512,
      system: [
        { text: CLAUDE_CODE_SYSTEM_PROMPT },
        { text: 'Check promotion eligibility', cacheControl: { type: 'ephemeral' } }
      ],
      messages: [{ role: 'user', content: 'Record: ...' }]
    })
    expect(capturedHeaders['anthropic-beta']).not.toContain(EXTENDED_CACHE_TTL_BETA)
    expect(capturedBody.system).toEqual([
      { type: 'text', text: CLAUDE_CODE_SYSTEM_PROMPT },
      { text: 'Check promotion eligibility', type: 'text', cache_control: { type: 'ephemeral' } }
    ])
  })

  it('decodes SSE text/event-stream responses with chunked input_json_delta, text_delta, and merged usage', async () => {
    const encoder = new TextEncoder()
    const chunks = [
      'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":50,"output_tokens":0,"cache_creation_input_tokens":10,"cache_read_input_tokens":5}}}\n\n',
      'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
      'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Done "}}\n\n',
      'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t1","name":"emit_reconciliation_decision","input":{}}}\n\n',
      'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"action\\":\\"ADD\\","}}\n\n',
      'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\\"reason\\":\\"novel\\"}"}}\n\n',
      'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":33}}\n\n'
    ]

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) {
          controller.enqueue(encoder.encode(chunk))
        }
        controller.close()
      }
    })

    const transport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key',
      fetchFn: async () =>
        new Response(stream, {
          status: 200,
          headers: { 'content-type': 'text/event-stream' }
        })
    })

    const res = await transport.complete({
      model: 'claude-sonnet-5-5',
      maxTokens: 1024,
      stream: true,
      system: 'Reconcile',
      messages: [{ role: 'user', content: 'incoming' }]
    })

    expect(res.text).toBe('Done')
    expect(res.toolUse).toEqual({
      name: 'emit_reconciliation_decision',
      input: { action: 'ADD', reason: 'novel' }
    })
    expect(res.stopReason).toBe('tool_use')
    expect(res.usage).toEqual({
      inputTokens: 50,
      outputTokens: 33,
      cacheCreationInputTokens: 10,
      cacheReadInputTokens: 5
    })
  })

  it('throws on mid-stream SSE error events and redacts secrets on HTTP/network errors while preserving prompt-too-long', async () => {
    const apiKey = 'sk-proxy-secret-xyz'
    const internalSecret = 'internal-secret-999'

    // 1. Mid-stream SSE error with secret leakage
    const sseErrorTransport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: apiKey,
      internalSecret,
      fetchFn: async () =>
        new Response(
          `event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"upstream failed for ${apiKey} / ${internalSecret}"}}\n\n`,
          { status: 200, headers: { 'content-type': 'text/event-stream' } }
        )
    })

    let sseErr: Error | null = null
    try {
      await sseErrorTransport.complete({
        model: 'claude-sonnet-5-5',
        maxTokens: 512,
        system: 'sys',
        messages: [{ role: 'user', content: 'hi' }]
      })
    } catch (e) {
      sseErr = e as Error
    }
    expect(sseErr).not.toBeNull()
    expect(sseErr!.message).not.toContain(apiKey)
    expect(sseErr!.message).not.toContain(internalSecret)
    expect(sseErr!.message).toContain('[REDACTED]')

    // 2. HTTP 400 prompt-too-long preserves parsePromptTooLong match
    const ptlTransport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: apiKey,
      internalSecret,
      fetchFn: async () =>
        new Response(
          JSON.stringify({
            type: 'error',
            error: {
              type: 'invalid_request_error',
              message: `prompt is too long: 210000 tokens > 200000 maximum (${apiKey})`
            }
          }),
          { status: 400, headers: { 'content-type': 'application/json' } }
        )
    })

    let ptlErr: Error | null = null
    try {
      await ptlTransport.complete({
        model: 'claude-sonnet-5-5',
        maxTokens: 512,
        system: 'sys',
        messages: [{ role: 'user', content: 'huge' }]
      })
    } catch (e) {
      ptlErr = e as Error
    }
    expect(ptlErr).not.toBeNull()
    expect(ptlErr!.message).not.toContain(apiKey)
    expect(parsePromptTooLong(ptlErr)).toEqual({ actual: 210000, limit: 200000 })

    // 3. Timeout aborts cleanly
    const timeoutTransport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: apiKey,
      timeoutMs: 25,
      fetchFn: async (_input, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new Error('aborted')))
        })
    })

    await expect(
      timeoutTransport.complete({
        model: 'claude-sonnet-5-5',
        maxTokens: 512,
        system: 'sys',
        messages: [{ role: 'user', content: 'slow' }]
      })
    ).rejects.toThrow(/timed out/i)
  })

  it('rejects within timeoutMs when SSE body stalls after HTTP 200 headers (ignoring init.signal) and cancels reader', async () => {
    const encoder = new TextEncoder()
    let streamCancelled = false

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":12,"output_tokens":0}}}\n\n'
          )
        )
        // Intentionally never closes and ignores init.signal
      },
      cancel() {
        streamCancelled = true
      }
    })

    const transport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key-sse-stall',
      timeoutMs: 40,
      fetchFn: async () =>
        new Response(stream, {
          status: 200,
          headers: { 'content-type': 'text/event-stream' }
        })
    })

    const result = await Promise.race([
      transport
        .complete({
          model: 'claude-sonnet-5-5',
          maxTokens: 512,
          stream: true,
          system: 'sys',
          messages: [{ role: 'user', content: 'stalled sse' }]
        })
        .then(
          () => 'resolved',
          err => `rejected:${err instanceof Error ? err.message : String(err)}`
        ),
      Bun.sleep(180).then(() => 'HUNG_PAST_TIMEOUT')
    ])

    expect(result).toMatch(/^rejected:.*timed out after 40ms/i)
    expect(streamCancelled).toBe(true)
  })

  it('rejects within timeoutMs when JSON body stalls after HTTP 200 headers (ignoring init.signal)', async () => {
    const encoder = new TextEncoder()
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('{"type":"message",'))
        // Intentionally never closes and ignores init.signal
      }
    })

    const transport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key-json-stall',
      timeoutMs: 40,
      fetchFn: async () =>
        new Response(stream, {
          status: 200,
          headers: { 'content-type': 'application/json' }
        })
    })

    const result = await Promise.race([
      transport
        .complete({
          model: 'claude-sonnet-5-5',
          maxTokens: 512,
          system: 'sys',
          messages: [{ role: 'user', content: 'stalled json' }]
        })
        .then(
          () => 'resolved',
          err => `rejected:${err instanceof Error ? err.message : String(err)}`
        ),
      Bun.sleep(180).then(() => 'HUNG_PAST_TIMEOUT')
    ])

    expect(result).toMatch(/^rejected:.*timed out after 40ms/i)
  })

  it('aborts cleanly and cancels reader when request.signal aborts mid-stream', async () => {
    const encoder = new TextEncoder()
    const externalController = new AbortController()
    let streamCancelled = false
    let enqueueFirstChunk!: () => void

    const firstChunkDelivered = new Promise<void>(resolve => {
      enqueueFirstChunk = resolve
    })

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":5,"output_tokens":0}}}\n\n'
          )
        )
        enqueueFirstChunk()
      },
      cancel() {
        streamCancelled = true
      }
    })

    const transport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key-abort',
      timeoutMs: 5000,
      fetchFn: async () =>
        new Response(stream, {
          status: 200,
          headers: { 'content-type': 'text/event-stream' }
        })
    })

    const pending = transport.complete({
      model: 'claude-sonnet-5-5',
      maxTokens: 512,
      stream: true,
      system: 'sys',
      messages: [{ role: 'user', content: 'abort mid stream' }],
      signal: externalController.signal
    })

    await firstChunkDelivered
    await Bun.sleep(10)
    externalController.abort()

    await expect(pending).rejects.toThrow(/Anthropic proxy request aborted/i)
    expect(streamCancelled).toBe(true)
  })

  it('rejects within timeoutMs when non-2xx error res.text() stalls after headers', async () => {
    const encoder = new TextEncoder()
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('{"error":{"message":"hanging'))
      }
    })

    const transport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key-err-stall',
      timeoutMs: 40,
      fetchFn: async () =>
        new Response(stream, {
          status: 500,
          headers: { 'content-type': 'application/json' }
        })
    })

    await expect(
      transport.complete({
        model: 'claude-sonnet-5-5',
        maxTokens: 512,
        system: 'sys',
        messages: [{ role: 'user', content: 'stalled 500 body' }]
      })
    ).rejects.toThrow(/timed out after 40ms/i)
  })

  it('suppresses late rejection from body promise when signal is already aborted on raceWithSignal entry', async () => {
    const externalController = new AbortController()
    const unhandled: unknown[] = []
    const onUnhandled = (reason: unknown): void => {
      unhandled.push(reason)
    }
    process.on('unhandledRejection', onUnhandled)

    try {
      const transport = createProxyOAuthLlmTransport({
        internalUrl: 'http://127.0.0.1:8081',
        proxyApiKey: 'ap-key-late-reject',
        timeoutMs: 5000,
        fetchFn: async () => {
          const fakeRes = {
            ok: true,
            status: 200,
            headers: {
              get: (name: string) => {
                if (name.toLowerCase() === 'content-type') {
                  externalController.abort()
                  return 'application/json'
                }
                return null
              }
            },
            json: () => Promise.reject(new Error('late async body rejection'))
          }
          return fakeRes as unknown as Response
        }
      })

      await expect(
        transport.complete({
          model: 'claude-sonnet-5-5',
          maxTokens: 512,
          system: 'sys',
          messages: [{ role: 'user', content: 'abort before json' }],
          signal: externalController.signal
        })
      ).rejects.toThrow(/Anthropic proxy request aborted/i)

      await Bun.sleep(20)
      expect(unhandled).toHaveLength(0)
    } finally {
      process.off('unhandledRejection', onUnhandled)
    }
  })

  it('propagates x-proxy-serving-token header on JSON, SSE, and HTTP error responses', async () => {
    const jsonTransport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key-serving-token',
      fetchFn: async () =>
        new Response(
          JSON.stringify({
            id: 'msg_1',
            type: 'message',
            role: 'assistant',
            stop_reason: 'end_turn',
            content: [{ type: 'text', text: 'ok' }],
            usage: { input_tokens: 10, output_tokens: 2 }
          }),
          {
            status: 200,
            headers: { 'content-type': 'application/json', 'x-proxy-serving-token': '6:Tom' }
          }
        )
    })
    const jsonRes = await jsonTransport.complete({
      model: 'claude-haiku-5-5',
      maxTokens: 64,
      system: 'sys',
      messages: [{ role: 'user', content: 'hi' }]
    })
    expect(jsonRes.servingToken).toBe('6:Tom')

    const sseTransport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key-serving-token',
      fetchFn: async () =>
        new Response(
          'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n' +
          'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n',
          {
            status: 200,
            headers: { 'content-type': 'text/event-stream', 'x-proxy-serving-token': 'fallback-pool' }
          }
        )
    })
    const sseRes = await sseTransport.complete({
      model: 'claude-haiku-5-5',
      maxTokens: 64,
      system: 'sys',
      messages: [{ role: 'user', content: 'hi' }],
      stream: true
    })
    expect(sseRes.servingToken).toBe('fallback-pool')

    const errTransport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key-serving-token',
      fetchFn: async () =>
        new Response(JSON.stringify({ error: { type: 'overloaded_error', message: 'busy' } }), {
          status: 529,
          headers: { 'content-type': 'application/json', 'x-proxy-serving-token': '6:Tom' }
        })
    })
    try {
      await errTransport.complete({
        model: 'claude-haiku-5-5',
        maxTokens: 64,
        system: 'sys',
        messages: [{ role: 'user', content: 'hi' }]
      })
      throw new Error('Expected rejection')
    } catch (error: any) {
      expect(error.status).toBe(529)
      expect(error.servingToken).toBe('6:Tom')
    }

    // HTTP 200 SSE error event reports servingToken via onResponseMeta and error.servingToken
    const sseErrTokens: string[] = []
    const sseErrTransport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key-serving-token',
      fetchFn: async () =>
        new Response(
          'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}\n\n',
          {
            status: 200,
            headers: { 'content-type': 'text/event-stream', 'x-proxy-serving-token': '6:Tom' }
          }
        )
    })
    try {
      await sseErrTransport.complete({
        model: 'claude-haiku-5-5',
        maxTokens: 64,
        system: 'sys',
        messages: [{ role: 'user', content: 'hi' }],
        stream: true,
        onResponseMeta: meta => {
          if (meta.servingToken) sseErrTokens.push(meta.servingToken)
        }
      })
      throw new Error('Expected SSE error rejection')
    } catch (error: any) {
      expect(sseErrTokens).toEqual(['6:Tom'])
      expect(error.servingToken).toBe('6:Tom')
    }

    // HTTP 200 malformed JSON reports servingToken via onResponseMeta and error.servingToken
    const badJsonTokens: string[] = []
    const badJsonTransport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key-serving-token',
      fetchFn: async () =>
        new Response('{not valid json', {
          status: 200,
          headers: { 'content-type': 'application/json', 'x-proxy-serving-token': '6:Tom' }
        })
    })
    try {
      await badJsonTransport.complete({
        model: 'claude-haiku-5-5',
        maxTokens: 64,
        system: 'sys',
        messages: [{ role: 'user', content: 'hi' }],
        onResponseMeta: meta => {
          if (meta.servingToken) badJsonTokens.push(meta.servingToken)
        }
      })
      throw new Error('Expected malformed JSON rejection')
    } catch (error: any) {
      expect(badJsonTokens).toEqual(['6:Tom'])
      expect(error.servingToken).toBe('6:Tom')
    }

    // HTTP 200 stalled body until timeout still fires onResponseMeta immediately on header receipt
    const stalledTokens: string[] = []
    const stalledStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('{"type":"message",'))
      }
    })
    const stalledTransport = createProxyOAuthLlmTransport({
      internalUrl: 'http://127.0.0.1:8081',
      proxyApiKey: 'ap-key-serving-token',
      timeoutMs: 35,
      fetchFn: async () =>
        new Response(stalledStream, {
          status: 200,
          headers: { 'content-type': 'application/json', 'x-proxy-serving-token': '6:Tom' }
        })
    })
    try {
      await stalledTransport.complete({
        model: 'claude-haiku-5-5',
        maxTokens: 64,
        system: 'sys',
        messages: [{ role: 'user', content: 'hi' }],
        onResponseMeta: meta => {
          if (meta.servingToken) stalledTokens.push(meta.servingToken)
        }
      })
      throw new Error('Expected timeout rejection')
    } catch (error: any) {
      expect(stalledTokens).toEqual(['6:Tom'])
      expect(error.servingToken).toBe('6:Tom')
    }
  })
})
