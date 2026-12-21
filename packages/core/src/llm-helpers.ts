import { buildToolCallParams } from './model-capabilities.js'
import {
  systemClock,
  type Clock,
  type CoreToolDefinition,
  type LlmCompletionResponse,
  type LlmResponseMeta,
  type LlmTransport,
  type TokenUsageRecorder
} from './ports.js'
import { buildCacheControl, type PromptCacheTtl } from './prompt-cache.js'
import { hasTokenUsage } from './token-usage.js'
import type { TokenUsage, TokenUsageSource } from './types.js'

export interface RecordLlmUsageParams {
  recorder?: TokenUsageRecorder
  clock?: Clock
  source: TokenUsageSource
  model: string
  usage?: TokenUsage
  sessionId?: string
  runId?: string
}

export function recordLlmUsage(params: RecordLlmUsageParams): void {
  if (!params.recorder || !params.usage || !hasTokenUsage(params.usage)) return
  const clock = params.clock ?? systemClock
  params.recorder.record({
    timestamp: clock.now(),
    source: params.source,
    model: params.model,
    ...(params.sessionId ? { sessionId: params.sessionId } : {}),
    ...(params.runId ? { runId: params.runId } : {}),
    inputTokens: params.usage.inputTokens,
    outputTokens: params.usage.outputTokens,
    cacheCreationInputTokens: params.usage.cacheCreationInputTokens,
    cacheReadInputTokens: params.usage.cacheReadInputTokens
  })
}

export interface CompleteWithToolRequest {
  llm: LlmTransport
  model: string
  maxTokens: number
  systemPrompt: string
  cacheTtl?: PromptCacheTtl
  userPrompt: string
  tool: CoreToolDefinition
  signal?: AbortSignal
  stream?: boolean
  onResponseMeta?: (meta: LlmResponseMeta) => void
  tokenUsage?: {
    recorder?: TokenUsageRecorder
    clock?: Clock
    source: TokenUsageSource
    sessionId?: string
    runId?: string
  }
}

export interface CompleteWithToolResponse {
  response: LlmCompletionResponse
  toolInput: unknown
  usage: TokenUsage
}

export async function completeWithTool(
  request: CompleteWithToolRequest
): Promise<CompleteWithToolResponse> {
  const toolParams = buildToolCallParams(request.model, request.tool.name, request.maxTokens)
  const response = await request.llm.complete({
    model: request.model,
    maxTokens: toolParams.max_tokens,
    toolChoice: toolParams.tool_choice,
    system: [
      { text: request.systemPrompt, cacheControl: buildCacheControl(request.cacheTtl ?? '1h') }
    ],
    messages: [{ role: 'user', content: request.userPrompt }],
    tools: [request.tool],
    ...(request.signal ? { signal: request.signal } : {}),
    ...(request.stream ? { stream: true } : {}),
    ...(request.onResponseMeta ? { onResponseMeta: request.onResponseMeta } : {})
  })

  if (request.tokenUsage) {
    recordLlmUsage({
      recorder: request.tokenUsage.recorder,
      clock: request.tokenUsage.clock,
      source: request.tokenUsage.source,
      model: request.model,
      usage: response.usage,
      sessionId: request.tokenUsage.sessionId,
      runId: request.tokenUsage.runId
    })
  }

  const toolInput = response.toolUse?.name === request.tool.name
    ? response.toolUse.input
    : undefined

  return {
    response,
    toolInput,
    usage: response.usage
  }
}
