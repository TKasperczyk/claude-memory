import type Anthropic from '@anthropic-ai/sdk'
import { randomUUID } from 'crypto'
import fs from 'fs'
import {
  DEFAULT_LOCAL_EMBEDDING_DIM,
  buildCacheControl as coreBuildCacheControl,
  escapeFilterValue,
  extractResponseText,
  extractTokenUsage,
  isToolUseBlock,
  type EmbeddingClient,
  type IdGenerator,
  type LlmCompletionRequest,
  type LlmCompletionResponse,
  type LlmTransport,
  type MemoryFilterOptions,
  type MemoryStore,
  type RetrievalEventSource,
  type SessionSuppressionStore,
  type TokenUsageEvent,
  type TokenUsageRecorder,
  type TranscriptContextProvider,
  type VectorSimilarQuery
} from '@claude-memory/core'
import { CLAUDE_CODE_SYSTEM_PROMPT, createAnthropicClient } from './anthropic.js'
import { embed, embedBatch } from './embed.js'
import * as lancedb from './lancedb.js'
import { buildFilter } from './lancedb-search.js'
import { listRetrievalEvents } from './retrieval-events.js'
import {
  loadSessionTracking,
  updateSessionPromptStateIfVersion,
  updateSessionRetrievalState
} from './session-tracking.js'
import { recordTokenUsageEventsAsync } from './token-usage-events.js'
import { parseTranscriptTurns } from './transcript.js'
import type { Config } from './types.js'

export const nodeIdGenerator: IdGenerator = {
  nextId: () => randomUUID()
}

export interface LocalLlmTransportOptions {
  cacheTtlOverride?: string
}

export function wrapAnthropicClientAsTransport(
  client: Anthropic,
  options: LocalLlmTransportOptions = {}
): LlmTransport {
  return {
    async complete(request: LlmCompletionRequest): Promise<LlmCompletionResponse> {
      const ttlOverride = options.cacheTtlOverride ?? process.env.CC_PROMPT_CACHE_TTL
      const systemMessages: Anthropic.Messages.TextBlockParam[] = [
        { type: 'text', text: CLAUDE_CODE_SYSTEM_PROMPT },
        ...(typeof request.system === 'string'
          ? [{ type: 'text' as const, text: request.system }]
          : request.system.map(block => ({
              type: 'text' as const,
              text: block.text,
              ...(block.cacheControl
                ? {
                    cache_control: coreBuildCacheControl(
                      block.cacheControl.ttl ?? '5m',
                      ttlOverride
                    ) as Anthropic.CacheControlEphemeral
                  }
                : {})
            })))
      ]

      const params: Anthropic.Messages.MessageCreateParamsNonStreaming = {
        model: request.model,
        max_tokens: request.maxTokens,
        system: systemMessages,
        messages: request.messages,
        ...(request.tools
          ? {
              tools: request.tools.map(t => ({
                name: t.name,
                description: t.description,
                input_schema: t.input_schema as Anthropic.Tool['input_schema']
              }))
            }
          : {}),
        ...(request.toolChoice
          ? { tool_choice: request.toolChoice as Anthropic.Messages.MessageCreateParams['tool_choice'] }
          : {})
      }

      const response = request.stream
        ? await client.messages.stream(params, request.signal ? { signal: request.signal } : undefined).finalMessage()
        : await client.messages.create(params, request.signal ? { signal: request.signal } : undefined)

      const toolBlock = response.content.find(block => isToolUseBlock(block))
      const text = extractResponseText(response.content as Array<{ type: string; text?: string }>)

      return {
        ...(toolBlock ? { toolUse: { name: toolBlock.name, input: toolBlock.input } } : {}),
        ...(text ? { text } : {}),
        usage: extractTokenUsage(response),
        stopReason: response.stop_reason ?? undefined
      }
    }
  }
}

export function createLocalLlmTransport(
  getClient: () => Promise<Anthropic | null> = createAnthropicClient,
  options: LocalLlmTransportOptions = {}
): LlmTransport {
  return {
    async complete(request: LlmCompletionRequest): Promise<LlmCompletionResponse> {
      if (request.signal?.aborted) {
        throw new Error('Request aborted')
      }
      const client = await getClient()
      if (request.signal?.aborted) {
        throw new Error('Request aborted')
      }
      if (!client) {
        throw new Error('No authentication available.')
      }
      return wrapAnthropicClientAsTransport(client, options).complete(request)
    }
  }
}

export function buildLanceDbFilterFromCore(filter?: MemoryFilterOptions): string | undefined {
  return buildFilter(filter)
}

function buildVectorSimilarSqlFilter(query: VectorSimilarQuery): string | undefined {
  const base = buildLanceDbFilterFromCore({
    project: query.project,
    includeGlobal: query.includeGlobal || query.includeSharedScopes,
    onlySharedScopes: query.includeSharedScopes && !query.project,
    type: query.crossType ? undefined : query.type,
    excludeType: query.excludeType,
    excludeId: query.excludeId,
    excludeIds: query.excludeIds,
    excludeDeprecated: query.excludeDeprecated
  })
  if (!query.scope) return base
  const scopeClause = `scope = '${escapeFilterValue(query.scope)}'`
  return base ? `(${base}) AND ${scopeClause}` : scopeClause
}

export function createLanceDbMemoryStore(
  config: Config,
  options: { flush?: lancedb.FlushMode } = {}
): MemoryStore {
  const writeOpts = options.flush ? { flush: options.flush } : {}
  return {
    hybridSearch: ((params: Parameters<typeof lancedb.hybridSearch>[0]) =>
      lancedb.hybridSearch(params, config)) as MemoryStore['hybridSearch'],
    bm25Search: params => lancedb.bm25Search(params, config),
    vectorSearchSimilar: query => {
      const embedding = Array.isArray(query.embedding) ? query.embedding : Array.from(query.embedding)
      return lancedb.vectorSearchSimilar(
        embedding,
        {
          filter: buildVectorSimilarSqlFilter(query),
          limit: query.limit,
          similarityThreshold: query.similarityThreshold
        },
        config
      )
    },
    findSimilarToRecord: (record, threshold, limit, findOpts) => {
      const extraFilter = findOpts?.excludeId
        ? `id <> '${escapeFilterValue(findOpts.excludeId)}'`
        : undefined
      return lancedb.findSimilar(record, threshold, limit, config, extraFilter, {
        crossType: findOpts?.crossType,
        includeSharedScopes: findOpts?.includeSharedScopes,
        ...(findOpts?.sameScopeAndProject ? { sameScopeAndProject: true } : {})
      })
    },
    getById: (id, getOpts) => lancedb.getRecord(id, config, getOpts),
    getByIds: (ids, getOpts) => lancedb.fetchRecordsByIds(ids, config, getOpts),
    query: opts => lancedb.queryRecords({
      filter: buildLanceDbFilterFromCore(opts.filter),
      limit: opts.limit,
      offset: opts.offset,
      includeEmbeddings: opts.includeEmbeddings
    }, config),
    iterate: opts => lancedb.iterateRecords({
      filter: buildLanceDbFilterFromCore(opts.filter),
      includeEmbeddings: opts.includeEmbeddings
    }, config),
    insert: record => lancedb.insertRecord(record, config, writeOpts),
    update: (id, updates) => lancedb.updateRecord(id, updates, config, writeOpts),
    patchMany: (ids, patch) => lancedb.patchRecordsByIds(ids, patch, config),
    incrementCounters: deltas => lancedb.incrementRecordsCounters(deltas, config),
    batchUpdate: (records, commonUpdates = {}) => lancedb.batchUpdateRecords(records, commonUpdates, config)
  }
}

export function createLocalEmbeddingClient(
  config: Config,
  options: { preferBatch?: boolean } = {}
): EmbeddingClient {
  return {
    dimensions: config.embeddings.dimensions ?? DEFAULT_LOCAL_EMBEDDING_DIM,
    async embed(texts: string[], embedOpts?: { signal?: AbortSignal; timeoutMs?: number }) {
      if (texts.length === 0) return []
      if (options.preferBatch || texts.length > 1) {
        return embedBatch(texts, config, embedOpts)
      }
      return [await embed(texts[0], config, embedOpts)]
    }
  }
}

export function createLocalSessionSuppressionStore(
  collection?: string,
  embeddingDim?: number
): SessionSuppressionStore {
  const trackingOptions = embeddingDim !== undefined ? { embeddingDim } : undefined
  return {
    load: (sessionId: string) => loadSessionTracking(sessionId, collection, trackingOptions),
    updatePromptStateIfVersion: (sessionId, update) =>
      updateSessionPromptStateIfVersion(sessionId, update, collection, trackingOptions),
    updateRetrievalState: (sessionId, update) =>
      updateSessionRetrievalState(sessionId, update, collection, trackingOptions)
  }
}

export function createLocalTokenUsageRecorder(collection?: string): TokenUsageRecorder {
  return {
    record: (event: TokenUsageEvent) => {
      recordTokenUsageEventsAsync([event], { collection })
    }
  }
}

export function createLocalTranscriptProvider(transcriptPath?: string): TranscriptContextProvider | undefined {
  if (!transcriptPath) return undefined
  return {
    async getRecentTurns(maxTurns: number, signal?: AbortSignal) {
      if (!fs.existsSync(transcriptPath)) return []
      return parseTranscriptTurns(transcriptPath, maxTurns, signal)
    }
  }
}

export function createLocalRetrievalEventSource(collection?: string): RetrievalEventSource {
  return {
    listEvents: (days: number) => listRetrievalEvents({ collection, days })
  }
}
