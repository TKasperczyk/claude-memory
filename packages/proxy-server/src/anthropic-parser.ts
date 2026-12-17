import { deriveUserPartsView, isPlainObject, normalizePortableProject } from '@claude-memory/core'
import type {
  ParsedAnchor,
  ParsedFailureInfo,
  ParsedPromptInfo,
  ParsedTurnKind,
  ParsedWireRequest
} from './wire-types.js'
import {
  SUBAGENT_HEADER_NAMES,
  stageAppendTextToField,
  stageAnchorFromTargetIndex,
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

const ANTHROPIC_PRIMARY_CWD_LINE_RE =
  /^[ \t]*(?:[-*•][ \t]+)?Primary working directory:[ \t]*([^\r\n]+?)[ \t]*\r?$/im
const ANTHROPIC_FALLBACK_CWD_LINE_RE =
  /^[ \t]*(?:[-*•][ \t]+)?(?:Current[ \t]+)?working directory:[ \t]*([^\r\n]+?)[ \t]*\r?$/im
const ANTHROPIC_ENVIRONMENT_HEADING_RE = /^[ \t]*#[ \t]+Environment\b/im
const ANTHROPIC_SYSTEM_MEMORY_SLUG_RE =
  /persistent (?:file-based|auto) memory(?: directory)? at `?[^\r\n`]*\/\.claude\/projects\/([A-Za-z0-9._-]+)\/memory\/?`?/i
const ANTHROPIC_TOOL_LOADED_ONLY_RE = /^(?:Tool loaded\.?(?:\s+|$))+$/i
const ANTHROPIC_WEB_SEARCH_SUBREQUEST_RE = /^Perform a web search for the query:/i
const ANTHROPIC_SUGGESTION_MODE_RE =
  /^\[SUGGESTION MODE:\s*Suggest what the user might naturally type next\b/i
const ANTHROPIC_AWAY_RECAP_RE = /^The user stepped away and is coming back\.\s+Recap\b/i
const ANTHROPIC_COMPACTION_TEXT_ONLY_RE =
  /^CRITICAL:\s*Respond with TEXT ONLY\.\s*Do NOT call any tools\.[\s\S]{0,800}\bYour task is to create a detailed summary of the conversation so far\b/i
const ANTHROPIC_COMPACTION_DIRECT_RE =
  /^Your task is to create a detailed summary of the conversation so far,\s+paying close attention to the user's explicit requests\b/i

function hasAnthropicToolResult(content: unknown): boolean {
  return Array.isArray(content) && content.some(block => isPlainObject(block) && block.type === 'tool_result')
}

function isAnthropicSyntheticSideTurnText(trimmedViewText: string): boolean {
  return (
    ANTHROPIC_SUGGESTION_MODE_RE.test(trimmedViewText)
    || ANTHROPIC_AWAY_RECAP_RE.test(trimmedViewText)
  )
}

function isAnthropicCompactionPromptText(trimmedViewText: string): boolean {
  return (
    ANTHROPIC_COMPACTION_TEXT_ONLY_RE.test(trimmedViewText)
    || ANTHROPIC_COMPACTION_DIRECT_RE.test(trimmedViewText)
  )
}

function extractTrailingPureUserTurn(
  messages: unknown[]
): { nonSystemCount: number; viewText: string } | null {
  let nonSystemCount = 0
  let lastNonSystem: unknown = null
  for (const msg of messages) {
    if (isPlainObject(msg) && msg.role === 'system') continue
    nonSystemCount += 1
    lastNonSystem = msg
  }
  if (nonSystemCount === 0 || !isPlainObject(lastNonSystem) || lastNonSystem.role !== 'user') {
    return null
  }
  if (hasAnthropicToolResult(lastNonSystem.content)) {
    return null
  }
  const { cleanParts } = extractAnthropicMessageText(lastNonSystem.content)
  if (cleanParts.length === 0) return null
  const viewText = deriveUserPartsView(cleanParts).viewText.trim()
  if (viewText.length === 0) return null
  return { nonSystemCount, viewText }
}

/** True iff the trailing Anthropic user turn is a Claude Code inline compaction summarization prompt. */
export function isAnthropicCompactionPromptTurn(messages: unknown[]): boolean {
  const trailing = extractTrailingPureUserTurn(messages)
  return (
    trailing !== null
    && trailing.nonSystemCount >= 2
    && isAnthropicCompactionPromptText(trailing.viewText)
  )
}

/** True iff `/v1/memory/observe` should ignore this Anthropic turn (WebSearch, suggestion mode, away recap). */
export function isAnthropicNonConversationObserveTurn(messages: unknown[]): boolean {
  const trailing = extractTrailingPureUserTurn(messages)
  if (!trailing) return false
  if (trailing.nonSystemCount === 1 && ANTHROPIC_WEB_SEARCH_SUBREQUEST_RE.test(trailing.viewText)) {
    return true
  }
  return isAnthropicSyntheticSideTurnText(trailing.viewText)
}
const PLAUSIBLE_CWD_PATH_RE = /^(?:\/|~(?:\/|$)|[A-Za-z]:[\\/])/
const ANTHROPIC_TEXT_BLOCK_TYPES: ReadonlySet<string> = new Set(['text'])

/**
 * Linear O(n) scanner for `<tag ...>...</tag>` blocks, avoiding quadratic
 * backtracking on unclosed tags in large user prompts on the `/prepare` hot path.
 */
function extractTaggedBlocksLinear(text: string, tagName: string): string[] {
  if (!text) return []
  const lower = text.toLowerCase()
  const openPrefix = `<${tagName}`
  const closePrefix = `</${tagName}`
  const blocks: string[] = []
  let pos = 0

  while (pos < lower.length) {
    const start = lower.indexOf(openPrefix, pos)
    if (start === -1) break
    const afterNameIdx = start + openPrefix.length
    const afterNameCh = lower[afterNameIdx]
    if (
      afterNameCh !== undefined
      && afterNameCh !== '>'
      && afterNameCh !== ' '
      && afterNameCh !== '\t'
      && afterNameCh !== '\n'
      && afterNameCh !== '\r'
      && afterNameCh !== '/'
    ) {
      pos = afterNameIdx
      continue
    }
    const openEnd = lower.indexOf('>', afterNameIdx)
    if (openEnd === -1) break

    let closeSearch = openEnd + 1
    let closeEnd = -1
    let closeStart = -1
    while (closeSearch < lower.length) {
      const candidate = lower.indexOf(closePrefix, closeSearch)
      if (candidate === -1) break
      const afterClose = candidate + closePrefix.length
      let scan = afterClose
      while (scan < lower.length && (lower[scan] === ' ' || lower[scan] === '\t' || lower[scan] === '\n' || lower[scan] === '\r')) {
        scan += 1
      }
      if (lower[scan] === '>') {
        closeStart = candidate
        closeEnd = scan + 1
        break
      }
      closeSearch = afterClose
    }
    if (closeEnd === -1 || closeStart === -1) break

    blocks.push(text.slice(openEnd + 1, closeStart))
    pos = closeEnd
  }

  return blocks
}

function matchAnthropicCwdLine(
  text: string,
  options: { requirePrimaryLabel: boolean; requirePlausiblePath: boolean }
): string | undefined {
  if (!text) return undefined
  const patterns = options.requirePrimaryLabel
    ? [ANTHROPIC_PRIMARY_CWD_LINE_RE]
    : [ANTHROPIC_PRIMARY_CWD_LINE_RE, ANTHROPIC_FALLBACK_CWD_LINE_RE]
  for (const re of patterns) {
    const match = re.exec(text)
    const candidate = match?.[1]?.trim()
    if (!candidate) continue
    if (options.requirePlausiblePath && !PLAUSIBLE_CWD_PATH_RE.test(candidate)) continue
    return candidate
  }
  return undefined
}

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
  const blocks = extractTaggedBlocksLinear(systemText, 'env')
  return blocks.map(inner => `<env>${inner}</env>`).join('\n')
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

export function isAnthropicSubagent(
  normalizedHeaders: Record<string, string>,
  system: unknown
): boolean {
  return SUBAGENT_HEADER_NAMES.some(name => name in normalizedHeaders) || systemMarksSubagent(system)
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

export function extractAnthropicMessageText(content: unknown): {
  rawText: string
  cleanText: string
  cleanParts: string[]
} {
  return extractTextContent(content, ANTHROPIC_TEXT_BLOCK_TYPES)
}

export function findLastAnthropicNonSystemIndex(messages: unknown[]): number {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const msg = messages[i]
    if (isPlainObject(msg) && msg.role === 'system') continue
    return i
  }
  return -1
}

export function extractAnthropicCwd(systemText: string, messages?: unknown[]): string | undefined {
  if (systemText) {
    for (const inner of extractTaggedBlocksLinear(systemText, 'env')) {
      const envCwd = matchAnthropicCwdLine(inner, { requirePrimaryLabel: false, requirePlausiblePath: false })
      if (envCwd) return envCwd
    }
  }

  // Claude Code 2.1.334+ (inline-tools / mid-conversation-tool-changes) places
  // `# Environment` / `Primary working directory:` in an inline `role: 'system'`
  // entry in `messages[]` (array of text blocks on turn 1, plain string on turn 2+).
  // Check this structured source before the unrestricted top-level `systemText`
  // fallback so example prose like `Working directory: /example/repo` cannot shadow it.
  if (Array.isArray(messages)) {
    for (const msg of messages) {
      if (!isPlainObject(msg) || msg.role !== 'system') continue
      const { rawText } = extractAnthropicMessageText(msg.content)
      if (!rawText) continue
      for (const inner of extractTaggedBlocksLinear(rawText, 'env')) {
        const cwd = matchAnthropicCwdLine(inner, { requirePrimaryLabel: true, requirePlausiblePath: true })
        if (cwd) return cwd
      }
      if (ANTHROPIC_ENVIRONMENT_HEADING_RE.test(rawText)) {
        const cwd = matchAnthropicCwdLine(rawText, { requirePrimaryLabel: true, requirePlausiblePath: true })
        if (cwd) return cwd
      }
    }
  }

  if (systemText) {
    const systemCwd = matchAnthropicCwdLine(systemText, { requirePrimaryLabel: false, requirePlausiblePath: false })
    if (systemCwd) return systemCwd
  }

  // Claude Code 2.1.332-2.1.333 placed `# Environment` / `Primary working directory:` inside a
  // `<system-reminder>` block in `messages[0]` rather than `body.system`. Restrict strictly
  // to `messages[0]` and require the `# Environment` heading + `Primary working directory:`
  // label so arbitrary reminders or later user turns cannot spoof project attribution.
  const firstMsg = Array.isArray(messages) ? messages[0] : undefined
  if (isPlainObject(firstMsg) && firstMsg.role === 'user') {
    const { rawText } = extractAnthropicMessageText(firstMsg.content)
    if (rawText) {
      for (const inner of extractTaggedBlocksLinear(rawText, 'env')) {
        const cwd = matchAnthropicCwdLine(inner, { requirePrimaryLabel: true, requirePlausiblePath: true })
        if (cwd) return cwd
      }
      for (const inner of extractTaggedBlocksLinear(rawText, 'system-reminder')) {
        if (!ANTHROPIC_ENVIRONMENT_HEADING_RE.test(inner)) continue
        const cwd = matchAnthropicCwdLine(inner, { requirePrimaryLabel: true, requirePlausiblePath: true })
        if (cwd) return cwd
      }
    }
  }

  return undefined
}

export function encodeClaudeProjectSlug(dirPath: string): string {
  const normalized = dirPath.trim().replace(/\\/g, '/').replace(/\/+$/, '')
  return normalized.replace(/[^A-Za-z0-9]/g, '-')
}

/**
 * Extracts Claude Code's trusted `.claude/projects/<slug>/memory/` project slug from
 * `body.system` (never from user-supplied messages). Used by `/prepare` to resolve a
 * previously verified `(cwd, project)` mapping when Turn 1 omits `# Environment`.
 */
export function extractAnthropicSystemMemorySlug(systemText: string): string | undefined {
  if (!systemText) return undefined
  const slugMatch = ANTHROPIC_SYSTEM_MEMORY_SLUG_RE.exec(systemText)
  const slug = slugMatch?.[1]?.trim()
  return slug || undefined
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

  if (h['x-app'] !== 'cli' && h['x-app'] !== 'cli-bg') {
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

  const messages = Array.isArray(body.messages) ? body.messages : []
  const systemText = extractAnthropicSystemText(body.system)
  const cwd = extractAnthropicCwd(systemText, messages)
  const envText = extractAnthropicEnvBlock(systemText)
  const portableProject = normalizePortableProject(cwd, envText ? { text: envText } : undefined)
  const projectSlug = !cwd ? extractAnthropicSystemMemorySlug(systemText) : undefined

  const nonSystemMessages = messages.filter(m => !(isPlainObject(m) && m.role === 'system'))
  const itemCount = nonSystemMessages.length
  const progressBytes = estimateProgressBytes(nonSystemMessages)
  const lastNonSystemIdx = findLastAnthropicNonSystemIndex(messages)

  // Always collect anchor targets so replay works on compaction, replay_only,
  // non-streaming retries, missing tools, structured output, and subagents.
  const collector = createAnchorCollector()
  let lastPromptInfo: {
    rawText: string
    cleanText: string
    viewText: string
    isPeerMessage: boolean
    anchorKey: string
    occurrenceIdx: number
  } | null = null

  for (let i = 0; i < messages.length; i += 1) {
    const msg = messages[i]
    if (!isPlainObject(msg) || msg.role !== 'user') continue

    const { rawText, cleanText, cleanParts } = extractAnthropicMessageText(msg.content)
    if (cleanText.length > 0) {
      const anchor = collector.addPromptAnchor(cleanText, msg)
      if (i === lastNonSystemIdx) {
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

  const isSubagent = isAnthropicSubagent(h, body.system)
  const rawReqClass = h['x-claude-code-request-class']
  const last = lastNonSystemIdx >= 0 ? messages[lastNonSystemIdx] : null
  const lastHasToolResult =
    isPlainObject(last) && last.role === 'user' && hasAnthropicToolResult(last.content)
  const trimmedTrailingUserView =
    !lastHasToolResult && lastPromptInfo ? lastPromptInfo.viewText.trim() : ''
  const isInlineCompactionPrompt =
    itemCount >= 2
    && trimmedTrailingUserView.length > 0
    && isAnthropicCompactionPromptText(trimmedTrailingUserView)
  const isCompactionRequest = !isSubagent && (isAnthropicCompactionHeaders(h) || isInlineCompactionPrompt)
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

  const isWebSearchSubrequest =
    itemCount === 1
    && trimmedTrailingUserView.length > 0
    && ANTHROPIC_WEB_SEARCH_SUBREQUEST_RE.test(trimmedTrailingUserView)
  const isSyntheticSideTurn =
    trimmedTrailingUserView.length > 0
    && isAnthropicSyntheticSideTurnText(trimmedTrailingUserView)
  const isSkippedHelperTurn = isWebSearchSubrequest || isSyntheticSideTurn

  const outputConfig = isPlainObject(body.output_config) ? body.output_config : null
  const eligibleForFresh =
    !isSubagent
    && !isSkippedHelperTurn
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
      progressBytes,
      ...(isSkippedHelperTurn ? { skipObserve: true } : {})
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
    ...(projectSlug ? { projectSlug } : {}),
    portableProject,
    anchorsInRequest: collector.anchorsInRequest,
    anchorTargets: collector.anchorTargets,
    itemCount,
    progressBytes
  }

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

      // Claude Code ToolSearch (`Tool loaded.`) and pure Skill loads (`Base directory for this skill:...`
      // without `ARGUMENTS:`) append synthetic text alongside `tool_result`. Classify them as replay
      // when derived human view text is empty so they never trigger prompt retrieval while preserving
      // real accompanying user steering text and all collected anchors.
      if (
        !lastPromptInfo
        || ANTHROPIC_TOOL_LOADED_ONLY_RE.test(lastPromptInfo.cleanText.trim())
        || lastPromptInfo.viewText.trim().length === 0
      ) {
        return { ...baseEligible, kind: 'replay' }
      }
    }
  }

  if (lastPromptInfo) {
    const prompt: ParsedPromptInfo = {
      cleanText: lastPromptInfo.cleanText,
      rawText: lastPromptInfo.rawText,
      viewText: lastPromptInfo.viewText,
      isPeerMessage: lastPromptInfo.isPeerMessage,
      occurrenceIdx: lastPromptInfo.occurrenceIdx,
      anchorKey: lastPromptInfo.anchorKey,
      turns: extractLastTurns(messages.slice(0, lastNonSystemIdx), 4, {
        isUser: msg => msg.role === 'user',
        isAssistant: msg => msg.role === 'assistant',
        extractCleanText: msg => extractAnthropicMessageText(msg.content).cleanText,
        extractUserParts: msg => extractAnthropicMessageText(msg.content).cleanParts
      })
    }
    return { ...baseEligible, kind: 'prompt', prompt }
  }

  return { ...baseEligible, kind: 'replay' }
}

function stageAnthropicText(target: Record<string, unknown>, injectedText: string) {
  return stageAppendTextToField(target, 'content', injectedText, ANTHROPIC_TEXT_BLOCK_TYPES)
}

function stageAnthropicAnchor(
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
    stageAnthropicText,
    stageAnthropicText
  )
}

export function applyAnthropicAnchor(...args: Parameters<typeof stageAnthropicAnchor>): boolean {
  const edit = stageAnthropicAnchor(...args)
  edit?.()
  return edit !== undefined
}

export const anthropicWireAdapter: WireProviderAdapter = {
  provider: 'anthropic',
  analyze: analyzeAnthropicRequest,
  stageAnchor: stageAnthropicAnchor
}
