import { deriveUserPartsView, isPlainObject, normalizePortableProject } from '@claude-memory/core'
import type {
  ParsedAnchor,
  ParsedFailureInfo,
  ParsedPromptInfo,
  ParsedTurnKind,
  ParsedWireRequest
} from './wire-types.js'
import {
  stageAppendTextToField,
  stageAnchorFromTargetIndex,
  createAnchorCollector,
  estimateProgressBytes,
  extractCodexShellFailureText,
  extractLastTurns,
  extractTextContent,
  isCodexJsExecOutputText,
  isShellToolName,
  makeNoopWireResult,
  normalizeHeaders,
  normalizeWirePath,
  parseCodexTurnMetadataHeader,
  resolveWireSessionId,
  type AnchorTargetIndex,
  type AnalyzedWireRequest,
  type WireAnalyzeParams,
  type WireProviderAdapter
} from './wire-utils.js'

export type {
  ParsedAnchor,
  ParsedFailureInfo,
  ParsedPromptInfo,
  ParsedTurnKind,
  ParsedWireRequest
}

const ENVIRONMENT_CONTEXT_BLOCK_RE =
  /<environment_context\b[^>]*>[\s\S]*?<\/environment_context\s*>/gi

const ENVIRONMENT_CWD_RE =
  /<environment_context\b[^>]*>[\s\S]*?<cwd>([^<\r\n]+)<\/cwd>[\s\S]*?<\/environment_context\s*>/gi

const CODEX_ALL_TEXT_TYPES: ReadonlySet<string> = new Set(['input_text', 'output_text', 'text'])
const CODEX_USER_TEXT_TYPES: ReadonlySet<string> = new Set(['input_text', 'text'])

export function isCodexUserItem(item: unknown): boolean {
  return (
    isPlainObject(item)
    && item.role === 'user'
    && (item.type === undefined || item.type === 'message')
  )
}

export function isCodexAssistantItem(item: unknown): boolean {
  return (
    isPlainObject(item)
    && (item.role === 'assistant' || item.type === 'agent_message')
  )
}

function isCodexToolOutputItem(item: unknown): boolean {
  return (
    isPlainObject(item)
    && (item.type === 'function_call_output' || item.type === 'custom_tool_call_output')
  )
}

export function extractCodexText(content: unknown): {
  rawText: string
  cleanText: string
  cleanParts: string[]
} {
  return extractTextContent(content, CODEX_ALL_TEXT_TYPES)
}

export function extractCodexRawStrings(item: unknown): string[] {
  if (!isPlainObject(item)) return []
  if (typeof item.content === 'string') return [item.content]
  if (!Array.isArray(item.content)) return []
  const out: string[] = []
  for (const part of item.content) {
    if (
      isPlainObject(part)
      && typeof part.type === 'string'
      && CODEX_ALL_TEXT_TYPES.has(part.type)
      && typeof part.text === 'string'
    ) {
      out.push(part.text)
    }
  }
  return out
}

export function extractCodexEnvironmentContext(
  instructions: unknown,
  input: unknown[]
): { cwd?: string; envText: string } {
  const candidates: string[] = []
  if (typeof instructions === 'string' && instructions.length > 0) {
    candidates.push(instructions)
  }
  for (const item of input) {
    candidates.push(...extractCodexRawStrings(item))
  }

  let latestCwd: string | undefined
  const envBlocks: string[] = []
  for (const text of candidates) {
    ENVIRONMENT_CWD_RE.lastIndex = 0
    let cwdMatch: RegExpExecArray | null
    while ((cwdMatch = ENVIRONMENT_CWD_RE.exec(text)) !== null) {
      const candidate = cwdMatch[1]?.trim()
      if (candidate) {
        latestCwd = candidate
      }
    }
    ENVIRONMENT_CONTEXT_BLOCK_RE.lastIndex = 0
    let envMatch: RegExpExecArray | null
    while ((envMatch = ENVIRONMENT_CONTEXT_BLOCK_RE.exec(text)) !== null) {
      envBlocks.push(envMatch[0])
    }
  }

  return {
    ...(latestCwd ? { cwd: latestCwd } : {}),
    envText: envBlocks.join('\n')
  }
}

export function parseCodexCallInput(item: Record<string, unknown>): unknown {
  const rawPayload = item.arguments ?? item.input
  if (typeof rawPayload === 'string') {
    try {
      return JSON.parse(rawPayload) as unknown
    } catch {
      return rawPayload
    }
  }
  return rawPayload
}

export function parseCommandFromCodexCallItem(item: Record<string, unknown>): string {
  const rawPayload = item.arguments ?? item.input
  let parsed: unknown = rawPayload
  if (typeof rawPayload === 'string') {
    try {
      parsed = JSON.parse(rawPayload)
    } catch {
      return rawPayload.trim()
    }
  }
  if (isPlainObject(parsed)) {
    const cmd = parsed.command ?? parsed.cmd
    if (typeof cmd === 'string') return cmd
    if (Array.isArray(cmd)) {
      return cmd.filter((p): p is string => typeof p === 'string').join(' ')
    }
  }
  return ''
}

export function extractCodexOutputText(
  output: unknown,
  options: { sanitize?: boolean } = {}
): string {
  const extracted = extractTextContent(output, CODEX_ALL_TEXT_TYPES)
  return options.sanitize === true ? extracted.cleanText : extracted.rawText
}

export function buildCodexCallMap(
  input: unknown[]
): Map<string, { name: string; input: unknown; command: string }> {
  const callMap = new Map<string, { name: string; input: unknown; command: string }>()
  for (const item of input) {
    if (!isPlainObject(item)) continue
    if (
      (item.type === 'function_call' || item.type === 'custom_tool_call')
      && typeof item.call_id === 'string'
      && typeof item.name === 'string'
    ) {
      callMap.set(item.call_id, {
        name: item.name,
        input: parseCodexCallInput(item),
        command: parseCommandFromCodexCallItem(item)
      })
    }
  }
  return callMap
}

export function analyzeCodexRequest(params: WireAnalyzeParams): AnalyzedWireRequest {
  const cleanPath = normalizeWirePath(params.path)
  if (cleanPath !== '/codex/responses' && cleanPath !== '/codex/responses/compact') {
    return makeNoopWireResult('openai')
  }

  if (!isPlainObject(params.body)) {
    return makeNoopWireResult('openai')
  }

  const h = normalizeHeaders(params.headers)
  const body = params.body
  const previousResponseId =
    typeof body.previous_response_id === 'string' && body.previous_response_id.trim().length > 0
      ? body.previous_response_id.trim()
      : undefined
  const isDeltaMode = previousResponseId !== undefined

  const resolvedSessionId = resolveWireSessionId({
    fallbackCandidates: [h['session-id'], h['thread-id'], body.prompt_cache_key],
    paramSessionId: params.sessionId
  })
  if (!resolvedSessionId) {
    return makeNoopWireResult('openai', { isDeltaMode, previousResponseId })
  }

  const input = Array.isArray(body.input) ? body.input : []
  const itemCount = input.length
  const progressBytes = estimateProgressBytes(input)

  const { cwd, envText } = extractCodexEnvironmentContext(body.instructions, input)
  const portableProject = normalizePortableProject(cwd, envText ? { text: envText } : undefined)

  // Always collect anchor targets so replay works on compaction, replay_only,
  // structured output, non-turn metadata, and subagents carrying parent history.
  const collector = createAnchorCollector()
  let lastPromptInfo: {
    rawText: string
    cleanText: string
    viewText: string
    isPeerMessage: boolean
    anchorKey: string
    occurrenceIdx: number
  } | null = null

  for (let i = 0; i < input.length; i += 1) {
    const item = input[i]
    if (!isPlainObject(item)) continue

    if (isCodexUserItem(item)) {
      const { rawText, cleanText, cleanParts } = extractCodexText(item.content)
      if (cleanText.length > 0) {
        const anchor = collector.addPromptAnchor(cleanText, item)
        if (i === input.length - 1) {
          const { viewText, isPeerMessage } = deriveUserPartsView(cleanParts)
          lastPromptInfo = {
            rawText,
            cleanText,
            viewText,
            isPeerMessage,
            anchorKey: anchor.anchorKey,
            occurrenceIdx: anchor.occurrenceIdx
          }
        }
      }
    } else if (
      isCodexToolOutputItem(item)
      && typeof item.call_id === 'string'
      && item.call_id.length > 0
    ) {
      collector.addToolAnchor(item.call_id, item)
    }
  }

  const parsedMeta = parseCodexTurnMetadataHeader(h['x-codex-turn-metadata'])
  const meta = parsedMeta.valid ? parsedMeta.meta : null
  const isSubagent =
    'x-openai-subagent' in h
    || (meta !== null && meta.agent_name !== undefined && meta.agent_name !== '/root')

  const isCompactPath = cleanPath === '/codex/responses/compact'
  const rawCompaction = isCompactPath || (parsedMeta.valid && meta?.request_kind === 'compact')

  const textConfig = isPlainObject(body.text) ? body.text : null
  const textFormat = textConfig && isPlainObject(textConfig.format) ? textConfig.format : null
  const formatType = textFormat?.type
  const isPlainTextFormat = typeof formatType !== 'string' || formatType === 'text'

  const isCompactionRequest = !isSubagent && rawCompaction && isPlainTextFormat
  if (isCompactionRequest) {
    return {
      eligible: true,
      provider: 'openai',
      kind: 'compaction',
      isCompactionRequest: true,
      isDeltaMode,
      ...(previousResponseId ? { previousResponseId } : {}),
      sessionId: resolvedSessionId,
      ...(cwd ? { cwd } : {}),
      portableProject,
      anchorsInRequest: collector.anchorsInRequest,
      anchorTargets: collector.anchorTargets,
      itemCount,
      progressBytes
    }
  }

  const eligibleForFresh =
    !isSubagent
    && parsedMeta.valid
    && meta !== null
    && meta.request_kind === 'turn'
    && isPlainTextFormat

  if (!eligibleForFresh) {
    return makeNoopWireResult('openai', {
      sessionId: resolvedSessionId,
      isDeltaMode,
      previousResponseId,
      cwd,
      portableProject,
      anchorsInRequest: collector.anchorsInRequest,
      anchorTargets: collector.anchorTargets,
      itemCount,
      progressBytes
    })
  }

  const baseEligible = {
    eligible: true as const,
    provider: 'openai' as const,
    isCompactionRequest: false as const,
    isDeltaMode,
    ...(previousResponseId ? { previousResponseId } : {}),
    sessionId: resolvedSessionId,
    ...(cwd ? { cwd } : {}),
    portableProject,
    anchorsInRequest: collector.anchorsInRequest,
    anchorTargets: collector.anchorTargets,
    itemCount,
    progressBytes
  }

  const last = input.length > 0 ? input[input.length - 1] : null
  if (!isPlainObject(last)) {
    return { ...baseEligible, kind: 'replay' }
  }

  if (isCodexToolOutputItem(last)) {
    const callMap = buildCodexCallMap(input)
    let runStart = input.length - 1
    while (runStart > 0 && isCodexToolOutputItem(input[runStart - 1])) {
      runStart -= 1
    }

    for (let i = runStart; i < input.length; i += 1) {
      const outputItem = input[i] as Record<string, unknown>
      const callId = typeof outputItem.call_id === 'string' ? outputItem.call_id : ''
      if (!callId) continue
      const outputText = extractCodexOutputText(outputItem.output)
      const mapped = callMap.get(callId)
      const isEligibleShellOutput =
        mapped === undefined
        || isShellToolName(mapped.name)
        || (mapped.name === 'wait' && isCodexJsExecOutputText(outputText))
      const failureText = isEligibleShellOutput
        ? extractCodexShellFailureText(outputItem, outputText)
        : null
      if (failureText !== null) {
        const failure: ParsedFailureInfo = {
          toolUseId: callId,
          toolName: mapped?.name ?? 'shell',
          command: mapped?.command ?? '',
          errorText: failureText,
          anchorKey: `tool:${callId}`
        }
        return { ...baseEligible, kind: 'failure', failure }
      }
    }

    return { ...baseEligible, kind: 'replay' }
  }

  if (lastPromptInfo) {
    const prompt: ParsedPromptInfo = {
      cleanText: lastPromptInfo.cleanText,
      rawText: lastPromptInfo.rawText,
      viewText: lastPromptInfo.viewText,
      isPeerMessage: lastPromptInfo.isPeerMessage,
      occurrenceIdx: lastPromptInfo.occurrenceIdx,
      anchorKey: lastPromptInfo.anchorKey,
      turns: extractLastTurns(input.slice(0, -1), 4, {
        isUser: isCodexUserItem,
        isAssistant: isCodexAssistantItem,
        extractCleanText: item => extractCodexText(item.content).cleanText,
        extractUserParts: item => extractCodexText(item.content).cleanParts
      })
    }
    return { ...baseEligible, kind: 'prompt', prompt }
  }

  return { ...baseEligible, kind: 'replay' }
}

function stageCodexUserText(target: Record<string, unknown>, injectedText: string) {
  return stageAppendTextToField(target, 'content', injectedText, CODEX_USER_TEXT_TYPES)
}

function stageCodexToolText(target: Record<string, unknown>, injectedText: string) {
  return stageAppendTextToField(target, 'output', injectedText, CODEX_ALL_TEXT_TYPES)
}

function stageCodexAnchor(
  parsedBody: Record<string, unknown>,
  anchor: ParsedAnchor,
  injectedText: string,
  anchorTargets?: AnchorTargetIndex
): (() => void) | undefined {
  if (!injectedText || !isPlainObject(parsedBody) || !anchorTargets) {
    return
  }
  return stageAnchorFromTargetIndex(
    anchorTargets,
    anchor,
    injectedText,
    stageCodexUserText,
    stageCodexToolText
  )
}

export function applyCodexAnchor(...args: Parameters<typeof stageCodexAnchor>): boolean {
  const edit = stageCodexAnchor(...args)
  edit?.()
  return edit !== undefined
}

export const codexWireAdapter: WireProviderAdapter = {
  provider: 'openai',
  analyze: analyzeCodexRequest,
  stageAnchor: stageCodexAnchor
}
