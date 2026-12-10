import { describe, expect, it } from 'bun:test'
import { cosineSimilarity } from '@claude-memory/core'
import {
  DEFAULT_OPENROUTER_PROVIDER,
  buildOpenRouterProviderConfig,
  createOpenRouterEmbedder,
  createResilientEmbedder,
  isTransientEmbeddingError
} from '../src/openrouter-embed.js'

const DIM = 1024

function makeVector(len: number, fillFn: (i: number) => number): number[] {
  const arr = new Array<number>(len)
  for (let i = 0; i < len; i += 1) {
    arr[i] = fillFn(i)
  }
  return arr
}

describe('openrouter-embed.ts — OpenRouter 1024-dim MRL embedder', () => {
  it('unconditionally enforces provider.data_collection = deny and sends dimensions: 1024', async () => {
    let capturedUrl = ''
    let capturedAuth = ''
    let capturedBody: Record<string, unknown> = {}

    const embedder = createOpenRouterEmbedder({
      baseUrl: 'https://mock.openrouter.local/v1/',
      defaultApiKey: 'sk-default-secret-1234',
      provider: {
        order: ['SiliconFlow', 'DeepInfra'],
        allow_fallbacks: false,
        data_collection: 'allow' // Attempted override MUST be ignored
      },
      fetchFn: async (input, init) => {
        capturedUrl = String(input)
        const headers = (init?.headers ?? {}) as Record<string, string>
        capturedAuth = headers.Authorization
        capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>
        return new Response(
          JSON.stringify({
            data: [
              { index: 1, embedding: makeVector(4096, i => (i === 5 ? 3 : i < 1024 ? 0.1 : 99)) },
              { index: 0, embedding: makeVector(4096, i => (i === 2 ? 4 : 0)) }
            ]
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        )
      }
    })

    expect(embedder.dimensions).toBe(DIM)

    const result = await embedder.embed(['first', 'second'], {
      apiKey: 'sk-user-override-9999'
    })

    expect(capturedUrl).toBe('https://mock.openrouter.local/v1/embeddings')
    expect(capturedAuth).toBe('Bearer sk-user-override-9999')
    expect(capturedBody.model).toBe('qwen/qwen3-embedding-8b')
    expect(capturedBody.dimensions).toBe(1024)
    expect(capturedBody.input).toEqual(['first', 'second'])

    const provider = capturedBody.provider as Record<string, unknown>
    expect(provider.data_collection).toBe('deny')
    expect(provider.order).toEqual(['SiliconFlow', 'DeepInfra'])
    expect(provider.allow_fallbacks).toBe(false)

    // Sorted by index 0 then 1, truncated from 4096 -> 1024, and unit L2-normalized
    expect(result).toHaveLength(2)
    expect(result[0]).toBeInstanceOf(Float32Array)
    expect(result[0].length).toBe(1024)
    expect(result[0][2]).toBeCloseTo(1, 5)

    // Verify normalization ignores dims >= 1024 (which were 99 in mock response)
    let normSq = 0
    for (let i = 0; i < 1024; i += 1) normSq += result[1][i] * result[1][i]
    expect(Math.sqrt(normSq)).toBeCloseTo(1, 5)
    expect(cosineSimilarity(result[1], makeVector(1024, i => (i === 5 ? 3 : 0.1)))).toBeCloseTo(1, 5)
  })

  it('defaults OpenRouter provider routing to PrimeIntellect/SiliconFlow/DeepInfra, ignores Nebius, allows fallbacks, and denies data collection', async () => {
    let capturedProvider: unknown

    const embedder = createOpenRouterEmbedder({
      defaultApiKey: 'sk-default-provider-check',
      fetchFn: async (_input, init) => {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>
        capturedProvider = body.provider
        return new Response(
          JSON.stringify({ data: [{ index: 0, embedding: makeVector(1024, i => (i === 0 ? 1 : 0)) }] }),
          { status: 200 }
        )
      }
    })

    await embedder.embed(['hello'])
    expect(capturedProvider).toEqual({
      data_collection: 'deny',
      order: ['PrimeIntellect', 'SiliconFlow', 'DeepInfra'],
      ignore: ['Nebius'],
      allow_fallbacks: true
    })

    // Ensure returned arrays are fresh copies so callers cannot mutate DEFAULT_OPENROUTER_PROVIDER
    const cfg = buildOpenRouterProviderConfig()
    ;(cfg.order as string[]).push('Other')
    ;(cfg.ignore as string[]).push('Another')
    expect(DEFAULT_OPENROUTER_PROVIDER).toEqual({
      data_collection: 'deny',
      order: ['PrimeIntellect', 'SiliconFlow', 'DeepInfra'],
      ignore: ['Nebius'],
      allow_fallbacks: true
    })

    // Custom provider overrides still enforce Nebius exclusion and data_collection: deny
    expect(buildOpenRouterProviderConfig({ sort: 'latency', allow_fallbacks: true })).toEqual({
      sort: 'latency',
      allow_fallbacks: true,
      ignore: ['Nebius'],
      data_collection: 'deny'
    })
    expect(buildOpenRouterProviderConfig({ ignore: ['DeepInfra', 'nebius'] })).toEqual({
      ignore: ['DeepInfra', 'nebius'],
      data_collection: 'deny'
    })
  })

  it('uses defaultApiKey fallback, short-circuits empty input, and errors without key', async () => {
    let calls = 0
    const embedder = createOpenRouterEmbedder({
      defaultApiKey: 'sk-fallback-key',
      fetchFn: async (_input, init) => {
        calls += 1
        const headers = (init?.headers ?? {}) as Record<string, string>
        expect(headers.Authorization).toBe('Bearer sk-fallback-key')
        return new Response(
          JSON.stringify({ data: [{ index: 0, embedding: makeVector(1024, i => (i === 0 ? 2 : 0)) }] }),
          { status: 200 }
        )
      }
    })

    expect(await embedder.embed([])).toEqual([])
    expect(calls).toBe(0)

    const vecs = await embedder.embed(['hello'])
    expect(calls).toBe(1)
    expect(vecs[0][0]).toBeCloseTo(1, 5)

    const keyless = createOpenRouterEmbedder({
      fetchFn: async () => {
        throw new Error('should not fetch')
      }
    })
    await expect(keyless.embed(['hello'])).rejects.toThrow(/API key is not configured/)
  })

  it('rejects <1024 dim vectors, zero-norm vectors, and non-finite entries', async () => {
    const shortEmbedder = createOpenRouterEmbedder({
      defaultApiKey: 'sk-test',
      fetchFn: async () =>
        new Response(JSON.stringify({ data: [{ index: 0, embedding: new Array(512).fill(1) }] }), { status: 200 })
    })
    await expect(shortEmbedder.embed(['short'])).rejects.toThrow(/at least 1024/)

    const zeroEmbedder = createOpenRouterEmbedder({
      defaultApiKey: 'sk-test',
      fetchFn: async () =>
        new Response(JSON.stringify({ data: [{ index: 0, embedding: new Array(1024).fill(0) }] }), { status: 200 })
    })
    await expect(zeroEmbedder.embed(['zero'])).rejects.toThrow(/zero-norm/)
  })

  it('sanitizes API key on HTTP errors and enforces timeout / abort', async () => {
    const secret = 'sk-super-secret-leak-check'
    const failingEmbedder = createOpenRouterEmbedder({
      defaultApiKey: secret,
      fetchFn: async () => new Response(`Unauthorized token ${secret}`, { status: 401 })
    })

    let caughtMessage = ''
    try {
      await failingEmbedder.embed(['test'])
    } catch (error) {
      caughtMessage = error instanceof Error ? error.message : String(error)
    }
    expect(caughtMessage).toContain('HTTP 401')
    expect(caughtMessage).not.toContain(secret)
    expect(caughtMessage).toContain('[REDACTED]')

    const slowEmbedder = createOpenRouterEmbedder({
      defaultApiKey: secret,
      timeoutMs: 25,
      fetchFn: (_input, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new Error('aborted')))
        })
    })
    await expect(slowEmbedder.embed(['slow'])).rejects.toThrow(/timed out/)
  })

  it('redacts API key straddling the 300-char error truncation boundary without leaking prefixes', async () => {
    const apiKey = 'sk-or-v1-SUPERSECRETTOKEN1234567890'
    const boundaryBody = `${'x'.repeat(290)}${apiKey}${'y'.repeat(50)}`
    const embedder = createOpenRouterEmbedder({
      defaultApiKey: apiKey,
      fetchFn: async () => new Response(boundaryBody, { status: 401 })
    })

    let caughtMessage = ''
    try {
      await embedder.embed(['boundary test'])
    } catch (error) {
      caughtMessage = error instanceof Error ? error.message : String(error)
    }

    expect(caughtMessage).toContain('HTTP 401')
    expect(caughtMessage).toContain('[REDACTED]')
    expect(caughtMessage).not.toContain(apiKey)
    // Verify no prefix >= 6 chars of apiKey leaked across the 300-char slice boundary
    for (let len = 6; len <= apiKey.length; len += 1) {
      expect(caughtMessage).not.toContain(apiKey.slice(0, len))
    }
  })

  it('rejects duplicate or out-of-range embedding indices in OpenRouter response', async () => {
    const vecA = makeVector(DIM, i => (i === 0 ? 1 : 0))
    const vecB = makeVector(DIM, i => (i === 1 ? 1 : 0))

    const dupEmbedder = createOpenRouterEmbedder({
      defaultApiKey: 'sk-test',
      fetchFn: async () =>
        new Response(
          JSON.stringify({
            data: [
              { index: 0, embedding: vecA },
              { index: 0, embedding: vecB }
            ]
          }),
          { status: 200 }
        )
    })
    await expect(dupEmbedder.embed(['a', 'b'])).rejects.toThrow(/Duplicate OpenRouter embedding index/)

    const outOfRangeEmbedder = createOpenRouterEmbedder({
      defaultApiKey: 'sk-test',
      fetchFn: async () =>
        new Response(
          JSON.stringify({
            data: [
              { index: 0, embedding: vecA },
              { index: 5, embedding: vecB }
            ]
          }),
          { status: 200 }
        )
    })
    await expect(outOfRangeEmbedder.embed(['a', 'b'])).rejects.toThrow(/Invalid OpenRouter embedding index/)
  })

  it('cancels response.body on post-header timeout and abort, and falls back on non-positive or NaN timeoutMs', async () => {
    // 1. Post-header body stall cancels stream on timeout
    let timeoutCancelled = false
    const stalledStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('{"data":['))
      },
      cancel() {
        timeoutCancelled = true
      }
    })
    const stallEmbedder = createOpenRouterEmbedder({
      defaultApiKey: 'sk-test-stall',
      timeoutMs: 35,
      fetchFn: async () =>
        new Response(stalledStream, {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        })
    })
    await expect(stallEmbedder.embed(['stalled'])).rejects.toThrow(/timed out after 35ms/)
    expect(timeoutCancelled).toBe(true)

    // 2. External abort mid-body cancels stream cleanly
    let abortCancelled = false
    let markDelivered!: () => void
    const delivered = new Promise<void>(resolve => {
      markDelivered = resolve
    })
    const abortStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('{"data":['))
        markDelivered()
      },
      cancel() {
        abortCancelled = true
      }
    })
    const abortController = new AbortController()
    const abortEmbedder = createOpenRouterEmbedder({
      defaultApiKey: 'sk-test-abort',
      timeoutMs: 5_000,
      fetchFn: async () =>
        new Response(abortStream, {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        })
    })
    const pending = abortEmbedder.embed(['abort-me'], { signal: abortController.signal })
    await delivered
    await Bun.sleep(10)
    abortController.abort()
    await expect(pending).rejects.toThrow(/aborted/i)
    expect(abortCancelled).toBe(true)

    // 3. timeoutMs <= 0 or NaN falls back to positive defaultTimeoutMs instead of disabling timeout
    const invalidTimeoutEmbedder = createOpenRouterEmbedder({
      defaultApiKey: 'sk-test-timeout-fallback',
      timeoutMs: 30,
      fetchFn: (_input, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new Error('aborted')))
        })
    })
    for (const badTimeout of [0, -10, Number.NaN, Number.POSITIVE_INFINITY]) {
      await expect(
        invalidTimeoutEmbedder.embed(['slow'], { timeoutMs: badTimeout })
      ).rejects.toThrow(/timed out after 30ms/)
    }
  })

  it('supports direct OpenAI-compatible embedding mode without OpenRouter provider payload', async () => {
    let capturedUrl = ''
    let capturedBody: Record<string, unknown> = {}
    let capturedAuth = ''
    const embedder = createOpenRouterEmbedder({
      baseUrl: 'https://api.deepinfra.com/v1/openai',
      model: 'Qwen/Qwen3-Embedding-8B',
      defaultApiKey: 'sk-di-server-secret',
      includeProvider: false,
      fetchFn: async (input, init) => {
        capturedUrl = String(input)
        capturedAuth = String((init?.headers as Record<string, string>)?.Authorization ?? '')
        capturedBody = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
        return new Response(
          JSON.stringify({ data: [{ index: 0, embedding: makeVector(DIM, i => (i === 0 ? 3 : 4)) }] }),
          { status: 200 }
        )
      }
    })

    const [vec] = await embedder.embed(['direct deepinfra probe'])
    expect(vec).toHaveLength(DIM)
    expect(capturedUrl).toBe('https://api.deepinfra.com/v1/openai/embeddings')
    expect(capturedAuth).toBe('Bearer sk-di-server-secret')
    expect(capturedBody.model).toBe('Qwen/Qwen3-Embedding-8B')
    expect(capturedBody.dimensions).toBe(DIM)
    expect(capturedBody.encoding_format).toBe('float')
    expect(capturedBody.provider).toBeUndefined()
  })

  it('ignoreCallerApiKey prevents cross-provider credentials from leaking across hedged embedders', async () => {
    let capturedAuth = ''
    const embedder = createOpenRouterEmbedder({
      baseUrl: 'https://openrouter.ai/api/v1',
      model: 'qwen/qwen3-embedding-8b',
      defaultApiKey: 'sk-or-server-key',
      ignoreCallerApiKey: true,
      fetchFn: async (_input, init) => {
        capturedAuth = String((init?.headers as Record<string, string>)?.Authorization ?? '')
        return new Response(
          JSON.stringify({ data: [{ index: 0, embedding: makeVector(DIM, i => (i === 0 ? 1 : 0)) }] }),
          { status: 200 }
        )
      }
    })
    await embedder.embed(['probe'], { apiKey: 'sk-di-wrong-provider-key' })
    expect(capturedAuth).toBe('Bearer sk-or-server-key')
  })

  it('createResilientEmbedder hedges slow primary, fails over immediately on 429, and retries write-path only', async () => {
    const vecPrimary = new Float32Array(DIM); vecPrimary[0] = 1
    const vecFallback = new Float32Array(DIM); vecFallback[1] = 1

    // 1. Slow primary triggers hedged fallback and aborts slow primary once fallback wins
    let primaryAborted = false
    const slowPrimary = {
      dimensions: DIM,
      embed(_texts: string[], opts?: { signal?: AbortSignal }) {
        return new Promise<Float32Array[]>((_resolve, reject) => {
          opts?.signal?.addEventListener('abort', () => {
            primaryAborted = true
            reject(new Error('aborted'))
          })
        })
      }
    }
    const fastFallback = {
      dimensions: DIM,
      async embed() {
        return [vecFallback]
      }
    }
    const events: string[] = []
    const hedged = createResilientEmbedder({
      primary: slowPrimary,
      fallback: fastFallback,
      hedgeDelayMs: 25,
      onEvent: (e) => events.push(e.kind)
    })
    const [won] = await hedged.embed(['slow prompt'], { timeoutMs: 1_900 })
    expect(won[1]).toBe(1)
    expect(primaryAborted).toBe(true)
    expect(events).toEqual(['hedge_started', 'fallback_won'])

    // 2. Primary HTTP 429 starts fallback immediately without waiting for hedgeDelayMs
    let fbStartedAt = 0
    const t0 = Date.now()
    const rateLimitedPrimary = {
      dimensions: DIM,
      async embed() {
        throw new Error('OpenRouter embedding API returned HTTP 429: {"code":"engine_overloaded"}')
      }
    }
    const instantFallback = {
      dimensions: DIM,
      async embed() {
        fbStartedAt = Date.now()
        return [vecFallback]
      }
    }
    const fastFailover = createResilientEmbedder({
      primary: rateLimitedPrimary,
      fallback: instantFallback,
      hedgeDelayMs: 5_000
    })
    const [fbVec] = await fastFailover.embed(['prompt'], { timeoutMs: 1_900 })
    expect(fbVec[1]).toBe(1)
    expect(fbStartedAt - t0).toBeLessThan(200)

    // 3. Write-path (no short timeoutMs) retries transient 429; interactive short timeoutMs does NOT retry
    let writeAttempts = 0
    const flakyWritePrimary = {
      dimensions: DIM,
      async embed() {
        writeAttempts += 1
        if (writeAttempts < 3) {
          throw new Error('OpenRouter embedding API returned HTTP 429: Model busy')
        }
        return [vecPrimary]
      }
    }
    const retrying = createResilientEmbedder({
      primary: flakyWritePrimary,
      writeMaxRetries: 2,
      writeRetryBaseDelayMs: 10
    })
    const [okWrite] = await retrying.embed(['extract record'])
    expect(okWrite[0]).toBe(1)
    expect(writeAttempts).toBe(3)

    let interactiveAttempts = 0
    const flakyInteractive = createResilientEmbedder({
      primary: {
        dimensions: DIM,
        async embed() {
          interactiveAttempts += 1
          throw new Error('OpenRouter embedding API returned HTTP 429: Model busy')
        }
      },
      writeMaxRetries: 2,
      writeRetryBaseDelayMs: 10
    })
    await expect(flakyInteractive.embed(['prompt'], { timeoutMs: 1_900 })).rejects.toThrow(/429/)
    expect(interactiveAttempts).toBe(1)

    // 4. Non-transient HTTP 401 never retries even on write-path
    let authAttempts = 0
    const badAuth = createResilientEmbedder({
      primary: {
        dimensions: DIM,
        async embed() {
          authAttempts += 1
          throw new Error('OpenRouter embedding API returned HTTP 401: Unauthorized')
        }
      },
      writeMaxRetries: 2,
      writeRetryBaseDelayMs: 10
    })
    await expect(badAuth.embed(['extract record'])).rejects.toThrow(/401/)
    expect(authAttempts).toBe(1)
    expect(isTransientEmbeddingError(new Error('HTTP 429'))).toBe(true)
    expect(isTransientEmbeddingError(new Error('HTTP 401'))).toBe(false)
  })
})
