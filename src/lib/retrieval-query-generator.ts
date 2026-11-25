import {
  QUERY_GENERATOR_SYSTEM_PROMPT,
  buildQueryTool,
  generateRetrievalQueryPlanCore,
  type RetrievalQueryPlan,
  type RetrievalQueryPlanGenerationResult
} from '@claude-memory/core'
import { createAnthropicClient } from './anthropic.js'
import { createLocalLlmTransport, createLocalTranscriptProvider } from './core-adapters.js'

export {
  QUERY_GENERATOR_SYSTEM_PROMPT,
  buildQueryTool,
  type RetrievalQueryPlan,
  type RetrievalQueryPlanGenerationResult
}

export async function generateRetrievalQueryPlan(
  prompt: string,
  transcriptPath: string | undefined,
  options: { signal?: AbortSignal; timeoutMs?: number; maxTurns?: number; expansionCount?: number } = {}
): Promise<RetrievalQueryPlanGenerationResult | null> {
  if (!prompt || !prompt.trim()) {
    return null
  }
  if (options.signal?.aborted) return null

  return generateRetrievalQueryPlanCore(prompt, createLocalLlmTransport(createAnthropicClient), {
    ...options,
    transcriptProvider: createLocalTranscriptProvider(transcriptPath)
  })
}
