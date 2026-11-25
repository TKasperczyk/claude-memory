import { createAnthropicClient } from '../anthropic.js'

const CLIENT_CACHE_TTL_MS = 5 * 60 * 1000
let cachedAnthropicClient: Awaited<ReturnType<typeof createAnthropicClient>> | undefined
let cachedAnthropicClientAt = 0

export async function getAnthropicClient(): Promise<Awaited<ReturnType<typeof createAnthropicClient>>> {
  const now = Date.now()
  if (cachedAnthropicClient !== undefined && now - cachedAnthropicClientAt < CLIENT_CACHE_TTL_MS) {
    return cachedAnthropicClient
  }

  cachedAnthropicClient = await createAnthropicClient()
  cachedAnthropicClientAt = now
  return cachedAnthropicClient
}
