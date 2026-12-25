import {
  RERANK_SYSTEM_PROMPT,
  buildRerankTool,
  redactSecrets,
  rerankRetrievedCandidatesCore,
  systemClock,
  type RerankCandidatesRequest as CoreRerankCandidatesRequest,
  type RerankCandidatesResult
} from '@claude-memory/core'
import { createAnthropicClient } from './anthropic.js'
import { createLocalLlmTransport, createLocalTranscriptProvider } from './core-adapters.js'

export {
  RERANK_SYSTEM_PROMPT,
  buildRerankTool,
  type RerankCandidatesResult
}

export interface RerankCandidatesRequest extends CoreRerankCandidatesRequest {
  transcriptPath?: string
}

export async function rerankRetrievedCandidates(
  request: RerankCandidatesRequest
): Promise<RerankCandidatesResult | null> {
  if (!request.prompt.trim() || request.candidates.length === 0 || request.maxRecords <= 0) {
    return null
  }
  if (request.signal?.aborted) return null

  return rerankRetrievedCandidatesCore(
    {
      ...request,
      prompt: redactSecrets(request.prompt, request.redactionSecrets),
      transcriptProvider: request.transcriptProvider ?? createLocalTranscriptProvider(request.transcriptPath)
    },
    createLocalLlmTransport(createAnthropicClient),
    systemClock
  )
}
