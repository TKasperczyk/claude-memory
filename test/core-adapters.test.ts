import type Anthropic from '@anthropic-ai/sdk'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { createLocalLlmTransport, wrapAnthropicClientAsTransport } from '../src/lib/core-adapters.js'

const originalCacheTtl = process.env.CC_PROMPT_CACHE_TTL

afterEach(() => {
  if (originalCacheTtl === undefined) {
    delete process.env.CC_PROMPT_CACHE_TTL
  } else {
    process.env.CC_PROMPT_CACHE_TTL = originalCacheTtl
  }
})

describe('core-adapters LLM transport', () => {
  it('applies cacheTtlOverride from options or CC_PROMPT_CACHE_TTL on cached system blocks', async () => {
    const createMock = vi.fn().mockResolvedValue({
      content: [{ type: 'text', text: 'ok' }],
      usage: { input_tokens: 10, output_tokens: 5 },
      stop_reason: 'end_turn'
    })
    const fakeClient = {
      messages: {
        create: createMock,
        stream: vi.fn()
      }
    } as unknown as Anthropic

    process.env.CC_PROMPT_CACHE_TTL = '5m'
    const envTransport = wrapAnthropicClientAsTransport(fakeClient)
    const response = await envTransport.complete({
      model: 'claude-sonnet-4-5',
      maxTokens: 512,
      system: [
        { text: 'static prompt', cacheControl: { type: 'ephemeral', ttl: '1h' } },
        { text: 'uncached tail' }
      ],
      messages: [{ role: 'user', content: 'hi' }]
    })

    expect(response.text).toBe('ok')
    expect(createMock).toHaveBeenCalledTimes(1)
    const [envParams] = createMock.mock.calls[0]!
    expect(envParams.max_tokens).toBe(512)
    expect(envParams.system[1].cache_control).toEqual({ type: 'ephemeral' })
    expect(envParams.system[2].cache_control).toBeUndefined()

    const explicitTransport = wrapAnthropicClientAsTransport(fakeClient, { cacheTtlOverride: '1h' })
    await explicitTransport.complete({
      model: 'claude-haiku-4-5',
      maxTokens: 256,
      system: [{ text: 'batch prompt', cacheControl: { type: 'ephemeral' } }],
      messages: [{ role: 'user', content: 'hi' }]
    })

    const [overrideParams] = createMock.mock.calls[1]!
    expect(overrideParams.system[1].cache_control).toEqual({ type: 'ephemeral', ttl: '1h' })
  })

  it('defers client creation until complete() and aborts before hitting Anthropic if signal is aborted', async () => {
    const createMock = vi.fn()
    const controller = new AbortController()
    const getClient = vi.fn(async () => {
      controller.abort()
      return { messages: { create: createMock, stream: vi.fn() } } as unknown as Anthropic
    })

    const transport = createLocalLlmTransport(getClient)
    expect(getClient).not.toHaveBeenCalled()

    await expect(transport.complete({
      model: 'claude-haiku-4-5',
      maxTokens: 128,
      system: 'sys',
      messages: [{ role: 'user', content: 'hi' }],
      signal: controller.signal
    })).rejects.toThrow('Request aborted')

    expect(getClient).toHaveBeenCalledTimes(1)
    expect(createMock).not.toHaveBeenCalled()
  })
})
