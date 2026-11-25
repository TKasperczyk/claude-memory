import { isPlainObject, normalizePortableProject } from '@claude-memory/core'
import type {
  ParsedAnchor,
  ParsedFailureInfo,
  ParsedPromptInfo,
  ParsedTurnKind,
  ParsedWireRequest
} from './wire-types.js'
import {
  SUBAGENT_HEADER_NAMES,
  appendTextInPlaceToField,
  applyAnchorFromTargetIndex,
  createAnchorCollector,
  estimateProgressBytes,
  extractLastTurns,
  extractTextContent,
  isAnthropicCompactionHeaders,
  isAnthropicPostCompactionHeaders,
  isShellToolName,
  makeNoopWireResult,
  normalizeHeaders,
  normalizeWirePath,
  resolveWireSessionId,
  validSessionId,
  type AnchorTargetIndex,
  type AnalyzedWireRequest,
  type WireAnalyzeParams,
  type WireProviderAdapter
} from './wire-utils.js'

export { validSessionId }

export type {
  ParsedAnchor,
  ParsedFailureInfo,
  ParsedPromptInfo,
  ParsedTurnKind,
  ParsedWireRequest
}

const ANTHROPIC_ENV_BLOCK_RE = /<env\b[^>]*>[\s\S]*?<\/env\s*>/gi
const ANTHROPIC_CWD_LINE_RE =
  /^[ \t]*(?:[-*•][ \t]+)?Primary working directory:[ \t]*([^\r\n]+?)[ \t]*\r?$/im
const ANTHROPIC_TEXT_BLOCK_TYPES: ReadonlySet<string> = new Set(['text'])

export function extractAnthropicSystemText(system: unknown): string {
  if (typeof system === 'string') return system
  if (!Array.isArray(system)) return ''
  const parts: string[] = []
  for (const block of system) {
    if (isPlainObject(block) && block.type === 'text' && typeof block.text === 'string') {
      parts.push(block.text)
    }
  }
  return parts.join('\n')
}

export function extractAnthropicEnvBlock(systemText: string): string {
  if (!systemText) return ''
  ANTHROPIC_ENV_BLOCK_RE.lastIndex = 0
  const blocks: string[] = []
  let match: RegExpExecArray | null
  while ((match = ANTHROPIC_ENV_BLOCK_RE.exec(systemText)) !== null) {
    blocks.push(match[0])
  }
  return blocks.join('\n')
}

function systemMarksSubagent(system: unknown): boolean {
  const texts: string[] = []
  if (typeof system === 'string') {
    texts.push(system)
  } else if (Array.isArray(system)) {
    for (const block of system) {
      if (isPlainObject(block) && block.type === 'text' && typeof block.text === 'string') {
        texts.push(block.text)
      }
    }
  }
  return texts.some(
    text => /^[ \t]*x-anthropic-billing-header:[^\r\n]*\bcc_is_subagent[ \t]*=[ \t]*true\b/im.test(text)
  )
}

function metadataSessionId(body: Record<string, unknown>): string | null {
  try {
    const metadataObj = isPlainObject(body.metadata) ? body.metadata : null
    if (!metadataObj) return null
    const raw = metadataObj.user_id
    const parsed =
      typeof raw === 'string'
        ? raw.length <= 4096
          ? JSON.parse(raw)
          : null
        : raw
    if (isPlainObject(parsed) && validSessionId(parsed.session_id)) {
      return parsed.session_id
    }
  } catch {
    // ignore malformed metadata.user_id
  }
  return null
}

export function extractAnthropicMessageText(content: unknown): { rawText: string; cleanText: string } {
  return extractTextContent(content, ANTHROPIC_TEXT_BLOCK_TYPES)
}

export function extractAnthropicCwd(systemText: string): string | undefined {
  if (!systemText) return undefined
  const envBlock = extractAnthropicEnvBlock(systemText)
  if (envBlock) {
    const inner = envBlock.replace(/<\/?env\b[^>]*>/gi, '\n')
    const envMatch = ANTHROPIC_CWD_LINE_RE.exec(inner)
    const envCwd = envMatch?.[1]?.trim()
    if (envCwd) return envCwd
  }
  const fallbackMatch = ANTHROPIC_CWD_LINE_RE.exec(systemText)
  const rawCwd = fallbackMatch?.[1]?.trim()
  return rawCwd && rawCwd.length > 0 ? rawCwd : undefined
}

export function extractAnthropicToolCommand(input: unknown): string {
  if (isPlainObject(input) && typeof input.command === 'string') {
    return input.command
  }
  if (isPlainObject(input) && Array.isArray(input.command)) {
    return input.command.filter((part): part is string => typeof part === 'string').join(' ')
  }
  return ''
}

export function extractAnthropicToolResultText(
  content: unknown,
  options: { sanitize?: boolean } = {}
): string {
  const extracted = extractTextContent(content, ANTHROPIC_TEXT_BLOCK_TYPES)
  return options.sanitize === true ? extracted.cleanText : extracted.rawText
}

export function buildAnthropicToolUseMap(
  messages: unknown[]
): Map<string, { name: string; input: unknown }> {
  const toolUseMap = new Map<string, { name: string; input: unknown }>()
  for (const msg of messages) {
    if (!isPlainObject(msg) || msg.role !== 'assistant' || !Array.isArray(msg.content)) continue
    for (const block of msg.content) {
      if (
        isPlainObject(block)
        && (block.type === 'tool_use' || block.type === 'server_tool_use')
        && typeof block.id === 'string'
        && typeof block.name === 'string'
      ) {
        toolUseMap.set(block.id, { name: block.name, input: block.input })
      }
    }
  }
  return toolUseMap
}

export function analyzeAnthropicRequest(params: WireAnalyzeParams): AnalyzedWireRequest {
  if (normalizeWirePath(params.path) !== '/v1/messages') {
    return makeNoopWireResult('anthropic')
  }

  if (!isPlainObject(params.body)) {
    return makeNoopWireResult('anthropic')
  }

  const h = normalizeHeaders(params.headers)
  const body = params.body

  if (h['x-app'] !== 'cli') {
    return makeNoopWireResult('anthropic')
  }
  if (!/^claude-cli\/\S+/.test(h['user-agent'] ?? '')) {
    return makeNoopWireResult('anthropic')
  }

  const resolvedSessionId = resolveWireSessionId({
    strictHeaderCandidate: h['x-claude-code-session-id'],
    secondaryCandidate: metadataSessionId(body),
    paramSessionId: params.sessionId
  })
  if (!resolvedSessionId) {
    return makeNoopWireResult('anthropic')
  }

  const systemText = extractAnthropicSystemText(body.system)
  const cwd = extractAnthropicCwd(systemText)
  const envText = extractAnthropicEnvBlock(systemText)
  const portableProject = normalizePortableProject(cwd, envText ? { text: envText } : undefined)

  const messages = Array.isArray(body.messages) ? body.messages : []
  const itemCount = messages.length
  const progressBytes = estimateProgressBytes(messages)

  // Always collect anchor targets so replay works on compaction, replay_only,
  // non-streaming retries, missing tools, structured output, and subagents.
  const collector = createAnchorCollector()
  let lastPromptInfo: {
    rawText: string
    cleanText: string
    anchorKey: string
    occurrenceIdx: number
  } | null = null

  for (let i = 0; i < messages.length; i += 1) {
    const msg = messages[i]
    if (!isPlainObject(msg) || msg.role !== 'user') continue

    const { rawText, cleanText } = extractAnthropicMessageText(msg.content)
    if (cleanText.length > 0) {
      const anchor = collector.addPromptAnchor(cleanText, msg)
      if (i === messages.length - 1) {
        lastPromptInfo = {
          rawText,
          cleanText,
          anchorKey: anchor.anchorKey,
          occurrenceIdx: anchor.occurrenceIdx
        }
      }
    }

    if (Array.isArray(msg.content)) {
      for (const block of msg.content) {
        if (
          isPlainObject(block)
          && block.type === 'tool_result'
          && typeof block.tool_use_id === 'string'
          && block.tool_use_id.length > 0
        ) {
          collector.addToolAnchor(block.tool_use_id, block)
        }
      }
    }
  }

  const isSubagent =
    SUBAGENT_HEADER_NAMES.some(name => name in h)
    || systemMarksSubagent(body.system)
  const rawReqClass = h['x-claude-code-request-class']
  const isCompactionRequest = !isSubagent && isAnthropicCompactionHeaders(h)
  const isPostCompaction =
    !isSubagent && !isCompactionRequest && isAnthropicPostCompactionHeaders(h)

  if (isCompactionRequest) {
    return {
      eligible: true,
      provider: 'anthropic',
      kind: 'compaction',
      isCompactionRequest: true,
      isDeltaMode: false,
      sessionId: resolvedSessionId,
      ...(cwd ? { cwd } : {}),
      portableProject,
      anchorsInRequest: collector.anchorsInRequest,
      anchorTargets: collector.anchorTargets,
      itemCount,
      progressBytes
    }
  }

  const outputConfig = isPlainObject(body.output_config) ? body.output_config : null
  const eligibleForFresh =
    !isSubagent
    && (rawReqClass === undefined || rawReqClass === 'main')
    && body.stream === true
    && Array.isArray(body.tools)
    && body.tools.length > 0
    && !outputConfig?.format
    && !body.output_format

  if (!eligibleForFresh) {
    return makeNoopWireResult('anthropic', {
      sessionId: resolvedSessionId,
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
    provider: 'anthropic' as const,
    isCompactionRequest: false as const,
    ...(isPostCompaction ? { isPostCompaction: true } : {}),
    isDeltaMode: false as const,
    sessionId: resolvedSessionId,
    ...(cwd ? { cwd } : {}),
    portableProject,
    anchorsInRequest: collector.anchorsInRequest,
    anchorTargets: collector.anchorTargets,
    itemCount,
    progressBytes
  }

  const last = messages.length > 0 ? messages[messages.length - 1] : null
  if (!isPlainObject(last) || last.role !== 'user') {
    return { ...baseEligible, kind: 'replay' }
  }

  if (Array.isArray(last.content)) {
    const toolResults = last.content.filter(
      (b): b is Record<string, unknown> => isPlainObject(b) && b.type === 'tool_result'
    )
    if (toolResults.length > 0) {
      const toolUseMap = buildAnthropicToolUseMap(messages)
      const failedShell = toolResults.find(block => {
        if (block.is_error !== true) return false
        const toolId = typeof block.tool_use_id === 'string' ? block.tool_use_id : ''
        if (!toolId) return false
        const mapped = toolUseMap.get(toolId)
        return mapped === undefined ? true : isShellToolName(mapped.name)
      })

      if (failedShell && typeof failedShell.tool_use_id === 'string') {
        const toolUseId = failedShell.tool_use_id
        const mapped = toolUseMap.get(toolUseId)
        const failure: ParsedFailureInfo = {
          toolUseId,
          toolName: mapped?.name ?? 'Bash',
          command: extractAnthropicToolCommand(mapped?.input),
          errorText: extractAnthropicToolResultText(failedShell.content),
          anchorKey: `tool:${toolUseId}`
        }
        return { ...baseEligible, kind: 'failure', failure }
      }
    }
  }

  if (lastPromptInfo) {
    const prompt: ParsedPromptInfo = {
      cleanText: lastPromptInfo.cleanText,
      rawText: lastPromptInfo.rawText,
      occurrenceIdx: lastPromptInfo.occurrenceIdx,
      anchorKey: lastPromptInfo.anchorKey,
      turns: extractLastTurns(messages.slice(0, -1), 4, {
        isUser: msg => msg.role === 'user',
        isAssistant: msg => msg.role === 'assistant',
        extractCleanText: msg => extractAnthropicMessageText(msg.content).cleanText
      })
    }
    return { ...baseEligible, kind: 'prompt', prompt }
  }

  return { ...baseEligible, kind: 'replay' }
}

function appendAnthropicText(target: Record<string, unknown>, injectedText: string): boolean {
  return appendTextInPlaceToField(target, 'content', injectedText, ANTHROPIC_TEXT_BLOCK_TYPES)
}

export function applyAnthropicAnchor(
  parsedBody: Record<string, unknown>,
  anchor: ParsedAnchor,
  injectedText: string,
  anchorTargets?: AnchorTargetIndex
): boolean {
  if (!injectedText || !isPlainObject(parsedBody) || !anchorTargets) {
    return false
  }
  return applyAnchorFromTargetIndex(
    anchorTargets,
    anchor,
    injectedText,
    appendAnthropicText,
    appendAnthropicText
  )
}

export const anthropicWireAdapter: WireProviderAdapter = {
  provider: 'anthropic',
  analyze: analyzeAnthropicRequest,
  applyAnchor: applyAnthropicAnchor
}
