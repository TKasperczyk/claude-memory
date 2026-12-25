import {
  MAX_ERROR_TOOL_RESULT_CHARS,
  MAX_TOOL_INPUT_CHARS,
  MAX_TOOL_RESULT_CHARS,
  deriveUserPartsView,
  isPlainObject,
  normalizePortableProject,
  redactSecrets,
  sha256Hex,
  stripStandaloneWrappersForView,
  type CoreToolCall,
  type CoreToolResult,
  type CoreTranscript,
  type CoreTranscriptEvent,
  type CoreTranscriptMessage
} from '@claude-memory/core'
import {
  buildAnthropicToolUseMap,
  classifyAnthropicCompactionPromptTurn,
  extractAnthropicCwd,
  extractAnthropicEnvBlock,
  extractAnthropicMessageText,
  extractAnthropicSystemText,
  extractAnthropicToolResultText,
  isAnthropicSubagent
} from './anthropic-parser.js'
import {
  buildCodexCallMap,
  extractCodexEnvironmentContext,
  extractCodexOutputText,
  extractCodexText,
  isCodexAssistantItem,
  isCodexUserItem,
  parseCodexCallInput
} from './codex-parser.js'
import {
  extractGeminiSessionMeta,
  geminiContentText,
  geminiContentTextParts,
  isGeminiCompactionRequest,
  matchGeminiFunctionResponses
} from './gemini-parser.js'
import { stripInjectedAndMachineText } from './text-sanitize.js'
import type { WireProvider } from './wire-types.js'
import {
  COMPACT_MAX_TEXT_CHARS,
  codexOutputFailed,
  detectCompactionFromWire,
  extractGeminiResponse,
  geminiFunctionId,
  geminiParts,
  isGeminiFunction,
  isGeminiTextPart,
  normalizeHeaders,
  partitionAnthropicUserParts,
  sanitizeCompactText,
  type CompactObserveSnapshot
} from './wire-utils.js'

export interface ObserveToolCallInput {
  id?: string
  name: string
  input?: unknown
}

export interface ObservePayload {
  provider: WireProvider
  path: string
  headers?: Record<string, string>
  sessionId: string
  namespace: string
  userId?: string
  openRouterApiKey?: string
  hasOpenRouterKey?: boolean
  isCompaction?: boolean
  snapshotId?: string
  requestBody?: string | Record<string, unknown>
  assistantText?: string
  toolCalls?: ObserveToolCallInput[]
}

export interface IngestCursor {
  msgCount: number
  tailHash: string
}

export interface ExtractObserveEventsOptions {
  existingEventCount: number
  hasPriorWatermark?: boolean
  lastIngestedMsgCount?: number
  lastIngestedTailHash?: string
  lastEventWasAssistantOrToolCall?: boolean
  nowMs: number
  snapshot?: CompactObserveSnapshot | null
}

export interface ExtractedObserveDelta {
  events: CoreTranscriptEvent[]
  cwd?: string
  project?: string
  ingestCursor?: IngestCursor
  lastEventWasResponse?: boolean
}

export function isCompactionPayload(payload: ObservePayload): boolean {
  if (payload.isCompaction === true || detectCompactionFromWire(payload.path, payload.headers)) return true
  if (payload.provider === 'google') {
    const contents = safeParseRequestBody(payload.requestBody)?.contents
    return Array.isArray(contents) && isGeminiCompactionRequest(contents)
  }
  if (payload.provider === 'anthropic') {
    const body = safeParseRequestBody(payload.requestBody)
    if (!body || !Array.isArray(body.messages)) return false
    const normalizedHeaders = payload.headers ? normalizeHeaders(payload.headers) : {}
    if (isAnthropicSubagent(normalizedHeaders, body.system)) return false
    return classifyAnthropicCompactionPromptTurn(body.messages) !== null
  }
  return false
}

export function safeParseRequestBody(
  raw: string | Record<string, unknown> | undefined
): Record<string, unknown> | null {
  if (!raw) return null
  if (isPlainObject(raw)) return raw
  if (typeof raw !== 'string') return null
  try {
    const parsed = JSON.parse(raw) as unknown
    return isPlainObject(parsed) ? parsed : null
  } catch {
    return null
  }
}

export function extractProjectMetaFromBody(
  provider: WireProvider,
  body: Record<string, unknown> | null
): { cwd?: string; project?: string } {
  if (!body) return {}
  if (provider === 'google') {
    const { cwd, portableProject } = extractGeminiSessionMeta(body.systemInstruction)
    return {
      ...(cwd ? { cwd } : {}),
      ...(portableProject.project ? { project: portableProject.project } : {})
    }
  }
  if (provider === 'anthropic') {
    const messages = Array.isArray(body.messages) ? body.messages : []
    const systemText = extractAnthropicSystemText(body.system)
    const cwd = extractAnthropicCwd(systemText, messages)
    const envText = extractAnthropicEnvBlock(systemText)
    const portable = normalizePortableProject(cwd, envText ? { text: envText } : undefined)
    return {
      ...(cwd ? { cwd } : {}),
      ...(portable.scope === 'project' && portable.project ? { project: portable.project } : {})
    }
  }
  const input = Array.isArray(body.input) ? body.input : []
  const env = extractCodexEnvironmentContext(body.instructions, input)
  const portable = normalizePortableProject(env.cwd, env.envText ? { text: env.envText } : undefined)
  return {
    ...(env.cwd ? { cwd: env.cwd } : {}),
    ...(portable.scope === 'project' && portable.project ? { project: portable.project } : {})
  }
}

export function extractProjectMetaFromPayload(
  payload: ObservePayload,
  snapshot?: CompactObserveSnapshot | null,
  parsedBody?: Record<string, unknown> | null
): { cwd?: string; project?: string } {
  if (snapshot) {
    const project =
      snapshot.portableProject.scope === 'project' && snapshot.portableProject.project
        ? snapshot.portableProject.project
        : undefined
    return {
      ...(snapshot.cwd ? { cwd: snapshot.cwd } : {}),
      ...(project ? { project } : {})
    }
  }
  const body = parsedBody !== undefined ? parsedBody : safeParseRequestBody(payload.requestBody)
  return extractProjectMetaFromBody(payload.provider, body)
}

function normalizedAnthropicCursorText(content: unknown): string {
  if (typeof content === 'string') {
    return sanitizeCompactText(content, COMPACT_MAX_TEXT_CHARS).trim()
  }
  if (!Array.isArray(content)) return ''
  const parts: string[] = []
  for (const block of content) {
    if (isPlainObject(block) && block.type === 'text' && typeof block.text === 'string') {
      const text = sanitizeCompactText(block.text, COMPACT_MAX_TEXT_CHARS)
      if (text) parts.push(text)
    }
  }
  return parts.join('\n').trim()
}

function isRetainedAnthropicConversationMessage(msg: unknown): msg is Record<string, unknown> {
  if (!isPlainObject(msg) || (msg.role !== 'user' && msg.role !== 'assistant')) return false
  if (typeof msg.content === 'string') {
    return sanitizeCompactText(msg.content, COMPACT_MAX_TEXT_CHARS).length > 0
  }
  if (!Array.isArray(msg.content)) return false
  for (const block of msg.content) {
    if (!isPlainObject(block) || typeof block.type !== 'string') continue
    if (block.type === 'text' && typeof block.text === 'string') {
      if (sanitizeCompactText(block.text, COMPACT_MAX_TEXT_CHARS).length > 0) return true
    } else if (
      ((block.type === 'tool_use' || block.type === 'server_tool_use') && typeof block.name === 'string')
      || block.type === 'tool_result'
    ) {
      return true
    }
  }
  return false
}

export function computeAnthropicMessageHash(msg: unknown): string {
  if (!isPlainObject(msg)) return sha256Hex('invalid')
  const role = typeof msg.role === 'string' ? msg.role : ''
  const cleanText = normalizedAnthropicCursorText(msg.content)
  const blockSigs: string[] = []
  if (Array.isArray(msg.content)) {
    for (const block of msg.content) {
      if (!isPlainObject(block)) continue
      if (
        (block.type === 'tool_use' || block.type === 'server_tool_use')
        && typeof block.name === 'string'
      ) {
        const id = typeof block.id === 'string' ? block.id : ''
        blockSigs.push(`tu:${id}:${block.name}`)
      } else if (block.type === 'tool_result') {
        const toolUseId = typeof block.tool_use_id === 'string' ? block.tool_use_id : ''
        if (toolUseId) {
          blockSigs.push(`tr:${toolUseId}`)
        } else {
          const outText = sanitizeCompactText(extractAnthropicToolResultText(block.content), 256)
          blockSigs.push(`tr::${outText}`)
        }
      }
    }
  }
  return sha256Hex(`${role}\0${cleanText}\0${blockSigs.join('|')}`)
}

export function computeCodexItemHash(item: unknown): string {
  if (!isPlainObject(item)) return sha256Hex('invalid')
  if (isCodexUserItem(item)) {
    return sha256Hex(`user\0${redactSecrets(extractCodexText(item.content).cleanText)}`)
  }
  if (isCodexAssistantItem(item)) {
    return sha256Hex(`assistant\0${redactSecrets(extractCodexText(item.content).cleanText)}`)
  }
  if (item.type === 'function_call' || item.type === 'custom_tool_call') {
    const callId = typeof item.call_id === 'string' ? item.call_id : ''
    const name = typeof item.name === 'string' ? item.name : ''
    return sha256Hex(`call\0${item.type}\0${callId}\0${name}`)
  }
  if (item.type === 'function_call_output' || item.type === 'custom_tool_call_output') {
    const callId = typeof item.call_id === 'string' ? item.call_id : ''
    if (callId) {
      return sha256Hex(`output\0${item.type}\0${callId}`)
    }
    const outText = redactSecrets(extractCodexOutputText(item.output, { sanitize: true })).slice(0, 256)
    return sha256Hex(`output\0${item.type}\0\0${outText}`)
  }
  const type = typeof item.type === 'string' ? item.type : ''
  const role = typeof item.role === 'string' ? item.role : ''
  return sha256Hex(`other\0${type}\0${role}`)
}

function findCursorEndIndex(
  items: unknown[],
  hashFn: (item: unknown) => string,
  lastIngestedMsgCount: number,
  lastIngestedTailHash: string
): number | null {
  if (items.length === 0 || !lastIngestedTailHash) return null
  const expectedIdx = lastIngestedMsgCount - 1
  // Fast path: exact index match preserves disambiguation when identical prompts repeat later.
  if (expectedIdx >= 0 && expectedIdx < items.length) {
    if (hashFn(items[expectedIdx]) === lastIngestedTailHash) {
      return expectedIdx + 1
    }
  }
  // Shifted array fallback (e.g. snapshot prefix trim or splice): match closest index to expectedIdx.
  let bestIdx = -1
  let bestDist = Number.POSITIVE_INFINITY
  const targetIdx = Math.max(
    0,
    Math.min(items.length - 1, expectedIdx >= 0 ? expectedIdx : items.length - 1)
  )
  for (let i = 0; i < items.length; i += 1) {
    if (hashFn(items[i]) === lastIngestedTailHash) {
      const dist = Math.abs(i - targetIdx)
      if (dist < bestDist || (dist === bestDist && i < bestIdx)) {
        bestDist = dist
        bestIdx = i
      }
    }
  }
  return bestIdx >= 0 ? bestIdx + 1 : null
}

function isCodexAssistantOrCallItem(item: unknown): boolean {
  if (!isPlainObject(item)) return false
  return (
    isCodexAssistantItem(item)
    || item.type === 'function_call'
    || item.type === 'custom_tool_call'
    || item.type === 'reasoning'
  )
}

const GEMINI_CURSOR_TEXT_CHARS = 256

function resolveObservedUserText(
  item: Record<string, unknown>,
  rawParts: readonly string[],
  joinedCleanText: string,
  isSnapshot: boolean
): string {
  if (isSnapshot) {
    if (item.snapshot_is_peer_message === true) return ''
    if (typeof item.snapshot_view_text === 'string') return item.snapshot_view_text
    return joinedCleanText
  }
  if (rawParts.length > 1) {
    const derived = deriveUserPartsView(rawParts)
    if (derived.isPeerMessage) return ''
    const postJoinView = stripStandaloneWrappersForView(joinedCleanText)
    if (derived.viewText !== postJoinView) return derived.viewText
  }
  return joinedCleanText
}

function hashGeminiContent(item: unknown, compact: boolean): string {
  if (!isPlainObject(item)) return sha256Hex('invalid')
  const signals: unknown[] = [item.role, sanitizeCompactText(geminiContentText(item, compact), GEMINI_CURSOR_TEXT_CHARS)]
  for (const part of geminiParts(item)) {
    if (isGeminiFunction(part.functionCall)) {
      signals.push(['call', part.functionCall.name, geminiFunctionId(part.functionCall)])
    } else if (isGeminiFunction(part.functionResponse)) {
      const { outputText, isError } = extractGeminiResponse(part.functionResponse)
      signals.push(['result', part.functionResponse.name, geminiFunctionId(part.functionResponse),
        sanitizeCompactText(outputText, GEMINI_CURSOR_TEXT_CHARS), isError])
    }
  }
  return sha256Hex(JSON.stringify(signals))
}

function extractGeminiObserveEvents(
  contents: unknown[],
  options: ExtractObserveEventsOptions,
  cwd?: string
): Pick<ExtractedObserveDelta, 'events' | 'ingestCursor'> {
  const events: CoreTranscriptEvent[] = []
  if (contents.length === 0) return { events }
  const {
    existingEventCount,
    hasPriorWatermark = false,
    lastIngestedMsgCount = 0,
    lastIngestedTailHash = '',
    lastEventWasAssistantOrToolCall = false,
    nowMs,
    snapshot
  } = options
  const hashContent = (item: unknown) => hashGeminiContent(item, Boolean(snapshot))
  const ingestCursor = { msgCount: contents.length, tailHash: hashContent(contents.at(-1)) }
  const cursorEnd = findCursorEndIndex(contents, hashContent, lastIngestedMsgCount, lastIngestedTailHash)
  const isShorter = lastIngestedMsgCount > contents.length
  const isContinuing = existingEventCount > 0 || hasPriorWatermark
  let startIdx = cursorEnd ?? (isContinuing && !isShorter ? contents.length - 1 : 0)
  // With a pruned or shifted cursor, retain the whole trailing result batch.
  if (cursorEnd === null && startIdx > 0 && geminiParts(contents[startIdx]).some(part => isGeminiFunction(part.functionResponse))) {
    while (startIdx > 0 && geminiParts(contents[startIdx - 1]).some(part => isGeminiFunction(part.functionResponse))) {
      startIdx -= 1
    }
  }
  let skipPriorResponse = cursorEnd !== null && lastEventWasAssistantOrToolCall
  const matches = matchGeminiFunctionResponses(contents)
  const eventMeta = { timestampMs: nowMs, ...(cwd ? { cwd } : {}) }

  for (let i = startIdx; i < contents.length; i += 1) {
    const content = contents[i]
    if (!isPlainObject(content) || (content.role !== 'user' && content.role !== 'model')) continue
    if (content.role === 'user') skipPriorResponse = false
    const textParts: Record<string, unknown>[] = []
    for (const part of geminiParts(content)) {
      if (isGeminiFunction(part.functionResponse)) {
        skipPriorResponse = false
        const result = part.functionResponse
        const matched = matches.get(part)
        const toolUseId = geminiFunctionId(result) ?? (matched && geminiFunctionId(matched))
        const { outputText, isError } = extractGeminiResponse(result)
        events.push({
          type: 'tool_result',
          ...(toolUseId ? { toolUseId } : {}),
          name: result.name,
          ...(matched?.args !== undefined ? { input: matched.args } : {}),
          outputText: stripInjectedAndMachineText(outputText),
          isError,
          ...eventMeta
        })
      } else if (!skipPriorResponse && content.role === 'model' && isGeminiFunction(part.functionCall)) {
        const call = part.functionCall
        const id = geminiFunctionId(call)
        events.push({
          type: 'tool_call',
          name: call.name,
          ...(id ? { id } : {}),
          ...(call.args !== undefined ? { input: call.args } : {}),
          ...eventMeta
        })
      } else if (!skipPriorResponse && isGeminiTextPart(part)) {
        textParts.push(part)
      }
    }
    const isSnapshot = Boolean(snapshot)
    if (content.role === 'user') {
      const parts = geminiContentTextParts({ role: content.role, parts: textParts }, isSnapshot)
      const text = resolveObservedUserText(content, parts, parts.join('\n'), isSnapshot)
      if (text) events.push({ type: 'user', text, ...eventMeta })
    } else {
      const text = geminiContentText({ role: content.role, parts: textParts }, isSnapshot)
      if (text) events.push({ type: 'assistant', text, ...eventMeta })
    }
  }
  return { events, ingestCursor }
}

export function extractEventsFromObservePayload(
  payload: ObservePayload,
  options: ExtractObserveEventsOptions
): ExtractedObserveDelta {
  const {
    existingEventCount,
    hasPriorWatermark = false,
    lastIngestedMsgCount = 0,
    lastIngestedTailHash = '',
    lastEventWasAssistantOrToolCall = false,
    nowMs,
    snapshot
  } = options
  const body = snapshot ? snapshot.requestBody : safeParseRequestBody(payload.requestBody)
  const meta = extractProjectMetaFromPayload(payload, snapshot, body)
  const cwd = meta.cwd
  const project = meta.project
  const events: CoreTranscriptEvent[] = []
  const isResumedOrContinuing = existingEventCount > 0 || hasPriorWatermark
  let ingestCursor: IngestCursor | undefined

  if (body) {
    if (payload.provider === 'anthropic') {
      const rawMessages = Array.isArray(body.messages) ? body.messages : []
      // Project onto the same user/assistant conversation sequence retained by
      // compactAnthropicMessages so raw and snapshot observe calls share identical
      // ordinals and hashes even across inline `role: 'system'` entries.
      const messages = rawMessages.filter(isRetainedAnthropicConversationMessage)
      const toolUseMap = buildAnthropicToolUseMap(messages)

      let startIdx = messages.length
      if (messages.length > 0) {
        ingestCursor = {
          msgCount: messages.length,
          tailHash: computeAnthropicMessageHash(messages[messages.length - 1])
        }

        if (lastIngestedTailHash) {
          const cursorEnd = findCursorEndIndex(
            messages,
            computeAnthropicMessageHash,
            lastIngestedMsgCount,
            lastIngestedTailHash
          )
          if (cursorEnd !== null) {
            startIdx = cursorEnd
            // The assistant message immediately following our last ingested request tail
            // was already captured via the prior turn's payload.assistantText / payload.toolCalls.
            if (
              startIdx < messages.length
              && lastEventWasAssistantOrToolCall
              && messages[startIdx]!.role === 'assistant'
            ) {
              startIdx += 1
            }
          } else if (lastIngestedMsgCount > 0 && messages.length < lastIngestedMsgCount) {
            // Compaction / rewind replaced history with a shorter sequence -> ingest all new items.
            startIdx = 0
          } else {
            // Unmatched tail with same/larger array length -> fall back safely to latest turn.
            startIdx = messages.length - 1
          }
        } else {
          startIdx = !isResumedOrContinuing && messages.length > 1
            ? 0
            : messages.length - 1
        }
      }

      for (let i = startIdx; i < messages.length; i += 1) {
        const msg = messages[i]
        if (!isPlainObject(msg)) continue

        if (msg.role === 'user') {
          if (Array.isArray(msg.content)) {
            for (const block of msg.content) {
              if (isPlainObject(block) && block.type === 'tool_result') {
                const toolUseId = typeof block.tool_use_id === 'string' ? block.tool_use_id : undefined
                const mapped = toolUseId ? toolUseMap.get(toolUseId) : undefined
                const outputText = extractAnthropicToolResultText(block.content, { sanitize: true })
                events.push({
                  type: 'tool_result',
                  ...(toolUseId ? { toolUseId } : {}),
                  ...(mapped?.name ? { name: mapped.name } : {}),
                  ...(mapped?.input !== undefined ? { input: mapped.input } : {}),
                  ...(outputText ? { outputText } : {}),
                  isError: block.is_error === true,
                  timestampMs: nowMs,
                  ...(cwd ? { cwd } : {})
                })
              }
            }
          }
          const { cleanText, cleanParts } = extractAnthropicMessageText(msg.content)
          const isSnapshot = Boolean(snapshot)
          let handbackText = ''
          let userText = ''
          if (isSnapshot) {
            if (typeof msg.snapshot_handback_text === 'string' && msg.snapshot_handback_text.length > 0) {
              handbackText = msg.snapshot_handback_text
            }
            userText = resolveObservedUserText(msg, cleanParts, cleanText, true)
          } else {
            const { humanParts, handbackParts } = partitionAnthropicUserParts(cleanParts)
            if (handbackParts.length > 0) {
              handbackText = handbackParts.join('\n')
            }
            if (humanParts.length > 0) {
              userText = resolveObservedUserText(msg, humanParts, humanParts.join('\n'), false)
            }
          }
          if (handbackText.length > 0) {
            events.push({
              type: 'assistant',
              text: handbackText,
              timestampMs: nowMs,
              ...(cwd ? { cwd } : {})
            })
          }
          if (userText.length > 0) {
            events.push({
              type: 'user',
              text: userText,
              timestampMs: nowMs,
              ...(cwd ? { cwd } : {})
            })
          }
        } else if (msg.role === 'assistant') {
          const { cleanText } = extractAnthropicMessageText(msg.content)
          if (cleanText.length > 0) {
            events.push({
              type: 'assistant',
              text: cleanText,
              timestampMs: nowMs,
              ...(cwd ? { cwd } : {})
            })
          }
          if (Array.isArray(msg.content)) {
            for (const block of msg.content) {
              if (
                isPlainObject(block)
                && (block.type === 'tool_use' || block.type === 'server_tool_use')
                && typeof block.name === 'string'
              ) {
                events.push({
                  type: 'tool_call',
                  name: block.name,
                  ...(typeof block.id === 'string' ? { id: block.id } : {}),
                  ...(block.input !== undefined ? { input: block.input } : {}),
                  timestampMs: nowMs,
                  ...(cwd ? { cwd } : {})
                })
              }
            }
          }
        }
      }
    } else if (payload.provider === 'google') {
      const contents = Array.isArray(body.contents) ? body.contents : []
      const delta = extractGeminiObserveEvents(contents, options, cwd)
      for (const event of delta.events) events.push(event)
      ingestCursor = delta.ingestCursor
    } else {
      const input = Array.isArray(body.input) ? body.input : []
      const callMap = buildCodexCallMap(input)

      const isDelta =
        snapshot?.isDeltaMode
        ?? (typeof body.previous_response_id === 'string' && body.previous_response_id.trim().length > 0)

      let startIdx = 0
      if (input.length > 0) {
        const tailHash = computeCodexItemHash(input[input.length - 1])
        ingestCursor = {
          msgCount: input.length,
          tailHash
        }

        const fallbackStartIndex = (): number => {
          if (!(isResumedOrContinuing || isDelta)) return 0
          let lastAssistantIdx = -1
          for (let i = input.length - 1; i >= 0; i -= 1) {
            const item = input[i]
            if (!isPlainObject(item)) continue
            if (
              isCodexAssistantItem(item)
              || item.type === 'function_call'
              || item.type === 'custom_tool_call'
            ) {
              lastAssistantIdx = i
              break
            }
          }
          if (lastAssistantIdx >= 0) {
            return lastAssistantIdx + 1
          }
          if (isResumedOrContinuing && !isDelta && input.length > 1) {
            return input.length - 1
          }
          return 0
        }

        if (isDelta) {
          if (
            lastIngestedTailHash
            && input.length === lastIngestedMsgCount
            && tailHash === lastIngestedTailHash
          ) {
            startIdx = input.length
          } else {
            startIdx = fallbackStartIndex()
          }
        } else if (lastIngestedTailHash) {
          const cursorEnd = findCursorEndIndex(
            input,
            computeCodexItemHash,
            lastIngestedMsgCount,
            lastIngestedTailHash
          )
          if (cursorEnd !== null) {
            startIdx = cursorEnd
            // Skip contiguous assistant/call/reasoning items immediately following our
            // last ingested tail because they were captured from the prior turn's response.
            if (lastEventWasAssistantOrToolCall) {
              while (startIdx < input.length && isCodexAssistantOrCallItem(input[startIdx])) {
                startIdx += 1
              }
            }
          } else if (lastIngestedMsgCount > 0 && input.length < lastIngestedMsgCount) {
            startIdx = 0
          } else {
            startIdx = fallbackStartIndex()
          }
        } else {
          startIdx = fallbackStartIndex()
        }
      }

      for (let i = startIdx; i < input.length; i += 1) {
        const item = input[i]
        if (!isPlainObject(item)) continue

        if (isCodexUserItem(item)) {
          const { cleanText, cleanParts } = extractCodexText(item.content)
          const text = resolveObservedUserText(item, cleanParts, cleanText, Boolean(snapshot))
          if (text.length > 0) {
            events.push({
              type: 'user',
              text,
              timestampMs: nowMs,
              ...(cwd ? { cwd } : {})
            })
          }
        } else if (isCodexAssistantItem(item)) {
          const { cleanText } = extractCodexText(item.content)
          if (cleanText.length > 0) {
            events.push({
              type: 'assistant',
              text: cleanText,
              timestampMs: nowMs,
              ...(cwd ? { cwd } : {})
            })
          }
        } else if (
          (item.type === 'function_call' || item.type === 'custom_tool_call')
          && typeof item.name === 'string'
        ) {
          events.push({
            type: 'tool_call',
            name: item.name,
            ...(typeof item.call_id === 'string' ? { id: item.call_id } : {}),
            input: parseCodexCallInput(item),
            timestampMs: nowMs,
            ...(cwd ? { cwd } : {})
          })
        } else if (item.type === 'function_call_output' || item.type === 'custom_tool_call_output') {
          const callId = typeof item.call_id === 'string' ? item.call_id : undefined
          const mapped = callId ? callMap.get(callId) : undefined
          const outputText = extractCodexOutputText(item.output, { sanitize: true })
          const isError = typeof item.snapshot_is_error === 'boolean'
            ? item.snapshot_is_error
            : codexOutputFailed(item, outputText)
          events.push({
            type: 'tool_result',
            ...(callId ? { toolUseId: callId } : {}),
            ...(mapped?.name ? { name: mapped.name } : {}),
            ...(mapped?.input !== undefined ? { input: mapped.input } : {}),
            ...(outputText ? { outputText } : {}),
            isError,
            timestampMs: nowMs,
            ...(cwd ? { cwd } : {})
          })
        }
      }
    }
  }

  let capturedResponse = false
  for (const tc of payload.toolCalls ?? []) {
    if (!tc || typeof tc.name !== 'string' || !tc.name.trim()) continue
    capturedResponse = true
    events.push({
      type: 'tool_call',
      name: tc.name.trim(),
      ...(typeof tc.id === 'string' && tc.id.trim() ? { id: tc.id.trim() } : {}),
      ...(tc.input !== undefined ? { input: tc.input } : {}),
      timestampMs: nowMs,
      ...(cwd ? { cwd } : {})
    })
  }

  if (typeof payload.assistantText === 'string' && payload.assistantText.trim().length > 0) {
    const cleanAssistant = stripInjectedAndMachineText(payload.assistantText)
    if (cleanAssistant.length > 0) {
      capturedResponse = true
      events.push({
        type: 'assistant',
        text: cleanAssistant,
        timestampMs: nowMs,
        ...(cwd ? { cwd } : {})
      })
    }
  }

  return {
    events,
    cwd,
    project,
    ...(ingestCursor ? { ingestCursor } : {}),
    ...(events.length > 0 ? { lastEventWasResponse: capturedResponse } : {})
  }
}

export function measureEventsChars(events: CoreTranscriptEvent[]): number {
  let total = 0
  for (const ev of events) {
    if (ev.type === 'user') {
      total += stripStandaloneWrappersForView(ev.text).length
    } else if (ev.type === 'assistant') {
      total += ev.text.length
    } else if (ev.type === 'tool_result') {
      const cap = ev.isError ? MAX_ERROR_TOOL_RESULT_CHARS : MAX_TOOL_RESULT_CHARS
      total += Math.min(ev.outputText?.length ?? 0, cap)
    } else if (ev.type === 'tool_call') {
      total += ev.name.length
      if (ev.input !== undefined) {
        try {
          total += Math.min(JSON.stringify(ev.input).length, MAX_TOOL_INPUT_CHARS)
        } catch {
          // ignore non-serializable input
        }
      }
    }
  }
  return total
}

export function countSubstantiveEvents(events: CoreTranscriptEvent[]): number {
  let count = 0
  for (const ev of events) {
    if (ev.type === 'user' && stripStandaloneWrappersForView(ev.text).length > 0) {
      count += 1
    } else if (ev.type === 'assistant' && ev.text.trim().length > 0) {
      count += 1
    } else if (ev.type === 'tool_result' && (ev.outputText ?? '').trim().length > 0) {
      count += 1
    } else if (ev.type === 'tool_call' && ev.name.trim().length > 0) {
      count += 1
    }
  }
  return count
}

export function buildCoreTranscript(events: CoreTranscriptEvent[]): CoreTranscript {
  const messages: CoreTranscriptMessage[] = []
  const toolCalls: CoreToolCall[] = []
  const toolResults: CoreToolResult[] = []

  for (const ev of events) {
    if (ev.type === 'user' || ev.type === 'assistant') {
      messages.push({
        role: ev.type,
        text: ev.text,
        ...(ev.timestampMs !== undefined ? { timestampMs: ev.timestampMs } : {}),
        ...(ev.rawTimestamp ? { rawTimestamp: ev.rawTimestamp } : {}),
        ...(ev.cwd ? { cwd: ev.cwd } : {})
      })
    } else if (ev.type === 'tool_call') {
      toolCalls.push({
        ...(ev.id ? { id: ev.id } : {}),
        name: ev.name,
        ...(ev.input !== undefined ? { input: ev.input } : {}),
        ...(ev.timestampMs !== undefined ? { timestampMs: ev.timestampMs } : {}),
        ...(ev.rawTimestamp ? { rawTimestamp: ev.rawTimestamp } : {}),
        ...(ev.cwd ? { cwd: ev.cwd } : {})
      })
    } else if (ev.type === 'tool_result') {
      toolResults.push({
        ...(ev.toolUseId ? { toolUseId: ev.toolUseId } : {}),
        ...(ev.name ? { name: ev.name } : {}),
        ...(ev.input !== undefined ? { input: ev.input } : {}),
        ...(ev.outputText !== undefined ? { outputText: ev.outputText } : {}),
        ...(ev.isError !== undefined ? { isError: ev.isError } : {}),
        ...(ev.metadata !== undefined ? { metadata: ev.metadata } : {}),
        ...(ev.timestampMs !== undefined ? { timestampMs: ev.timestampMs } : {}),
        ...(ev.rawTimestamp ? { rawTimestamp: ev.rawTimestamp } : {}),
        ...(ev.cwd ? { cwd: ev.cwd } : {})
      })
    }
  }

  return {
    messages,
    events,
    toolCalls,
    toolResults,
    parseErrors: 0
  }
}
