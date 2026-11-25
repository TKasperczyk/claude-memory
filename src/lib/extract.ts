import {
  buildMemoryWriteHintSection,
  coerceExtractionResult as coerceExtractionResultCore,
  emptyTokenUsage,
  extractRecordsCore,
  formatTranscript,
  parsePromptTooLong,
  rateInjectedMemoriesCore,
  sanitizeExtractionFailure,
  systemClock,
  type CoerceExtractionOptions,
  type ExtractionContext,
  type ExtractionFailure,
  type InjectedMemoryEntry,
  type MemoryRecord,
  type TokenUsage
} from '@claude-memory/core'
import { createAnthropicClient } from './anthropic.js'
import { REMEMBER_MARKER } from './claude-commands.js'
import {
  createLocalTokenUsageRecorder,
  nodeIdGenerator,
  wrapAnthropicClientAsTransport
} from './core-adapters.js'
import { isCatchAllDirectory } from './scope-attribution.js'
import type { Transcript } from './transcript.js'
import { DEFAULT_CONFIG, type Config } from './types.js'

export {
  buildMemoryWriteHintSection,
  formatTranscript,
  parsePromptTooLong,
  sanitizeExtractionFailure,
  type ExtractionContext
}

export function coerceExtractionResult(
  input: unknown,
  context: ExtractionContext,
  options: CoerceExtractionOptions = {}
): MemoryRecord[] {
  return coerceExtractionResultCore(input, context, {
    ids: nodeIdGenerator,
    clock: systemClock,
    isCatchAllProject: isCatchAllDirectory,
    ...options
  })
}

/**
 * Extract structured knowledge records from a parsed conversation transcript.
 */
export async function extractRecords(
  transcript: Transcript,
  context: ExtractionContext,
  config: Config = DEFAULT_CONFIG
): Promise<{
  records: MemoryRecord[]
  helpfulMemoryIds?: string[]
  usefulnessRated?: boolean
  tokenUsage: TokenUsage
  error?: ExtractionFailure
}> {
  const client = await createAnthropicClient()
  if (!client) {
    console.error('[claude-memory] No authentication available. Set ANTHROPIC_API_KEY or run kira login.')
    return {
      records: [],
      tokenUsage: emptyTokenUsage(),
      error: {
        kind: 'no_auth',
        message: 'No authentication available. Set ANTHROPIC_API_KEY or run kira login.'
      }
    }
  }

  return extractRecordsCore(transcript, context, {
    llm: wrapAnthropicClientAsTransport(client),
    model: config.extraction.model,
    maxTokens: config.extraction.maxTokens,
    clock: systemClock,
    ids: nodeIdGenerator,
    tokenUsage: createLocalTokenUsageRecorder(config.lancedb.table),
    isCatchAllProject: isCatchAllDirectory,
    rememberMarker: REMEMBER_MARKER,
    includeStaticDocsGuidance: true,
    includeWriteHintsGuidance: true
  })
}

export async function rateInjectedMemories(
  transcript: Transcript,
  injectedMemories: InjectedMemoryEntry[],
  config: Config = DEFAULT_CONFIG,
  attribution: { sessionId?: string; runId?: string } = {}
): Promise<{ helpfulIds: string[]; tokenUsage: TokenUsage }> {
  if (injectedMemories.length === 0) {
    return { helpfulIds: [], tokenUsage: emptyTokenUsage() }
  }

  const client = await createAnthropicClient()
  if (!client) {
    throw new Error('No authentication available for usefulness rating. Set ANTHROPIC_API_KEY or run kira login.')
  }

  return rateInjectedMemoriesCore(transcript, injectedMemories, {
    llm: wrapAnthropicClientAsTransport(client),
    model: config.extraction.model,
    maxTokens: config.extraction.maxTokens,
    clock: systemClock,
    tokenUsage: createLocalTokenUsageRecorder(config.lancedb.table),
    sessionId: attribution.sessionId,
    runId: attribution.runId
  })
}
