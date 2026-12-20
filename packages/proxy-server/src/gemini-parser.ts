import { deriveUserPartsView, isPlainObject, normalizePortableProject, sha256Hex } from '@claude-memory/core'
import {
  extractGeminiHumanText,
  isGeminiCompactionPrompt,
  isInjectedMemoryBlock,
  stripGeminiPromptBoilerplate,
  stripInjectedAndMachineText,
  stripTrailingInjectedSuffix
} from './text-sanitize.js'
import type { ParsedFailureInfo, ParsedPromptInfo } from './wire-types.js'
import {
  GEMINI_MEMORY_CONTEXT_FIELD,
  createAnchorCollector,
  estimateProgressBytes,
  extractGeminiResponse,
  extractLastTurns,
  geminiFunctionId,
  geminiParts,
  isGeminiFunction,
  isGeminiTextPart,
  isShellToolName,
  makeNoopWireResult,
  normalizeWirePath,
  resolveWireSessionId,
  stageAnchorFromTargetIndex,
  type AnalyzedWireRequest,
  type GeminiFunction,
  type WireAnalyzeParams,
  type WireProviderAdapter
} from './wire-utils.js'

const GEMINI_GENERATE_PATH_RE = /^\/v1beta\/models\/[^/:]+:(?:streamGenerateContent|generateContent)$/
const USER_INFORMATION_RE = /<user_information>([\s\S]*?)<\/user_information>/i
const CONTEXT_SUMMARY_RE = /^\s*<CONTEXT_SUMMARY>[\s\S]*?(?:<\/CONTEXT_SUMMARY>|$)/i
const USER_REQUEST_START_RE = /^\s*<USER_REQUEST>/i

function isGeminiMachineOnlyUserContent(
  content: Record<string, unknown>,
  parts: Record<string, unknown>[]
): boolean {
  if (content.role !== 'user' || parts.length === 0) return false
  return parts.every(part =>
    isGeminiTextPart(part)
    && !USER_REQUEST_START_RE.test(part.text)
    && !isGeminiCompactionPrompt(part.text)
    && !stripInjectedAndMachineText(stripGeminiPromptBoilerplate(part.text))
  )
}

export function extractGeminiSessionMeta(systemInstruction: unknown): {
  sessionId?: string
  cwd?: string
  portableProject: ReturnType<typeof normalizePortableProject>
} {
  const systemText = geminiParts(systemInstruction).filter(isGeminiTextPart).map(part => part.text).join('\n')
  const info = USER_INFORMATION_RE.exec(systemText)?.[1] ?? ''
  const sessionId = /^[ \t]*Conversation ID:[ \t]*([^\r\n]+)/im.exec(info)?.[1]?.trim()
  const commandCwd = /^[ \t]*Command Working Directory:[ \t]*([^\r\n]+)/im.exec(info)?.[1]?.trim()
  const firstWorkspace = /^[ \t]*Active Workspaces:[ \t]*\r?\n[ \t]*-[ \t]*([^\r\n]+)/im.exec(info)?.[1]?.trim()
  const cwd = [commandCwd, firstWorkspace].find(value => value && /^(?:\/|[a-z]:[\\/]|\\\\)/i.test(value))
  return { sessionId, cwd, portableProject: normalizePortableProject(cwd) }
}

export function geminiContentTextParts(content: Record<string, unknown>, compact = false): string[] {
  return geminiParts(content).filter(isGeminiTextPart).map(part =>
    content.role === 'user' && !compact
      ? extractGeminiHumanText(part.text)
      : stripInjectedAndMachineText(part.text)
  ).filter(Boolean)
}

export function geminiContentText(content: Record<string, unknown>, compact = false): string {
  return geminiContentTextParts(content, compact).join('\n')
}

export function geminiCompactionSummary(contents: unknown[]): string | undefined {
  const firstText = geminiParts(contents[0]).find(isGeminiTextPart)?.text
  return firstText ? CONTEXT_SUMMARY_RE.exec(firstText)?.[0].trim() : undefined
}

export function isGeminiCompactionRequest(contents: unknown[]): boolean {
  const last = contents.at(-1)
  return isPlainObject(last) && last.role === 'user'
    && geminiParts(last).some(part => isGeminiTextPart(part) && isGeminiCompactionPrompt(part.text))
}

interface PendingGeminiCalls {
  calls: Set<GeminiFunction>
  ambiguousResponses: number
}

/**
 * Correlate results in wire order. An anonymous result may consume the sole
 * outstanding call of that name. Once a parallel batch is ambiguous, skip its
 * anonymous results even when only one response remains.
 */
export function matchGeminiFunctionResponses(contents: unknown[]): Map<Record<string, unknown>, GeminiFunction> {
  const matches = new Map<Record<string, unknown>, GeminiFunction>()
  const pending = new Map<string, PendingGeminiCalls>()
  for (const content of contents) {
    if (!isPlainObject(content) || (content.role !== 'user' && content.role !== 'model')) continue
    for (const part of geminiParts(content)) {
      if (content.role === 'model' && isGeminiFunction(part.functionCall)) {
        const call = part.functionCall
        let group = pending.get(call.name)
        if (!group) {
          group = { calls: new Set(), ambiguousResponses: 0 }
          pending.set(call.name, group)
        }
        group.calls.add(call)
      } else if (isGeminiFunction(part.functionResponse)) {
        const response = part.functionResponse
        const group = pending.get(response.name)
        if (!group) continue
        const id = geminiFunctionId(response)
        const byId = id ? Array.from(group.calls).filter(call => geminiFunctionId(call) === id) : []
        const solePending = group.ambiguousResponses === 0 && group.calls.size === 1
          ? group.calls.values().next().value
          : undefined
        const call = byId.length === 1 ? byId[0] : solePending && (!id || !geminiFunctionId(solePending))
          ? solePending
          : undefined
        if (call) {
          group.calls.delete(call)
          matches.set(part, call)
        } else if (!id) {
          group.ambiguousResponses += 1
        }
        if (group.calls.size <= group.ambiguousResponses) pending.delete(response.name)
      }
    }
  }
  return matches
}

function extractGeminiCommand(args: unknown): string {
  if (!isPlainObject(args)) return ''
  const command = args.CommandLine ?? args.command ?? args.cmd
  if (typeof command === 'string') return command
  return Array.isArray(command) ? command.filter(part => typeof part === 'string').join(' ') : ''
}

export function analyzeGeminiRequest(params: WireAnalyzeParams): AnalyzedWireRequest {
  if (!GEMINI_GENERATE_PATH_RE.test(normalizeWirePath(params.path)) || !Array.isArray(params.body.contents)) {
    return makeNoopWireResult('google')
  }
  const contents = params.body.contents
  const { sessionId: wireSessionId, cwd, portableProject } = extractGeminiSessionMeta(params.body.systemInstruction)
  const sessionId = resolveWireSessionId({
    secondaryCandidate: wireSessionId,
    paramSessionId: params.sessionId
  })
  if (!sessionId) return makeNoopWireResult('google', { cwd, portableProject })

  const first = contents[0]
  const firstText = geminiParts(first).find(isGeminiTextPart)?.text ?? ''
  const summary = geminiCompactionSummary(contents)
  if (!isPlainObject(first) || first.role !== 'user' || (!summary && !extractGeminiHumanText(firstText))) {
    return makeNoopWireResult('google', { sessionId, cwd, portableProject })
  }

  // Distinguish repeated prompts/calls after compaction from their pre-compaction
  // occurrences while keeping the same anchor keys as the new prefix grows.
  const collector = createAnchorCollector(summary ? sha256Hex(summary) : '')
  const toolMatches = matchGeminiFunctionResponses(contents)
  let prompt: Omit<ParsedPromptInfo, 'turns'> | undefined
  let promptContentIdx = -1
  let failure: ParsedFailureInfo | undefined
  for (let i = 0; i < contents.length; i += 1) {
    const content = contents[i]
    if (!isPlainObject(content)) {
      prompt = undefined
      promptContentIdx = -1
      failure = undefined
      continue
    }
    const parts = geminiParts(content)
    const hasToolResponse = parts.some(part => isGeminiFunction(part.functionResponse))
    let updatedPrompt = false
    if (content.role === 'user') {
      const humanParts = parts.filter(isGeminiTextPart)
        .map(part => ({ part, clean: extractGeminiHumanText(part.text) }))
        .filter(({ clean }) => clean)
      const last = humanParts.at(-1)
      if (last) {
        const cleanParts = humanParts.map(({ clean }) => clean)
        const cleanText = cleanParts.join('\n')
        const rawText = humanParts.map(({ part }) => part.text).join('\n')
        const { viewText, isPeerMessage } = deriveUserPartsView(cleanParts)
        prompt = { cleanText, rawText, viewText, isPeerMessage, ...collector.addPromptAnchor(cleanText, last.part) }
        promptContentIdx = i
        updatedPrompt = true
      }
    }

    // Preserve the latest genuine human prompt across trailing machine-only user contents
    // (e.g. <SYSTEM_MESSAGE> task completions, restart/cancel notices, metadata) while
    // clearing on model turns, tool outputs, or non-machine user content.
    if (!updatedPrompt && (hasToolResponse || !isGeminiMachineOnlyUserContent(content, parts))) {
      prompt = undefined
      promptContentIdx = -1
    }

    // agy can split one batch of tool results across several consecutive contents.
    if (updatedPrompt || !hasToolResponse) failure = undefined
    for (const part of parts) {
      const call = toolMatches.get(part)
      if (!call || !isShellToolName(call.name) || !isGeminiFunction(part.functionResponse)) continue
      const { outputText, isError } = extractGeminiResponse(part.functionResponse)
      const command = extractGeminiCommand(call.args)
      const errorText = stripInjectedAndMachineText(outputText)
      const toolUseId = geminiFunctionId(call) ?? geminiFunctionId(part.functionResponse)
        ?? `anonymous:${sha256Hex(JSON.stringify([call.name, command, errorText]))}`
      // Register tool anchor on every matched shell response so historical injections
      // remain replayable even if error classification rules tighten across deploys.
      const { anchorKey } = collector.addToolAnchor(toolUseId, part.functionResponse)
      if (!isError) continue
      failure = { toolUseId, toolName: call.name, command, errorText, anchorKey }
    }
  }

  const base = {
    provider: 'google' as const,
    sessionId,
    cwd,
    portableProject,
    anchorsInRequest: collector.anchorsInRequest,
    anchorTargets: collector.anchorTargets,
    itemCount: contents.length,
    progressBytes: estimateProgressBytes(contents),
    isDeltaMode: false as const
  }
  if (isGeminiCompactionRequest(contents)) {
    return { ...base, eligible: true, kind: 'compaction', isCompactionRequest: true }
  }

  const config = params.body.generationConfig
  if (isPlainObject(config) && (
    (typeof config.responseMimeType === 'string' && config.responseMimeType !== 'text/plain')
    || config.responseSchema || config.responseJsonSchema
  )) {
    return makeNoopWireResult('google', base)
  }
  const eligible = { ...base, eligible: true, isCompactionRequest: false, isPostCompaction: Boolean(summary) }
  if (failure) return { ...eligible, kind: 'failure', failure }
  if (!prompt) return { ...eligible, kind: 'replay' }
  const turns = extractLastTurns(contents.slice(0, promptContentIdx), 4, {
    isUser: content => content.role === 'user',
    isAssistant: content => content.role === 'model',
    extractCleanText: content => geminiContentText(content),
    extractUserParts: content => geminiContentTextParts(content)
  })
  return { ...eligible, kind: 'prompt', prompt: { ...prompt, turns } }
}

export const geminiWireAdapter: WireProviderAdapter = {
  provider: 'google',
  analyze: analyzeGeminiRequest,
  stageAnchor(_body, anchor, injectedText, anchorTargets) {
    if (!injectedText || !anchorTargets) return
    return stageAnchorFromTargetIndex(
      anchorTargets,
      anchor,
      injectedText,
      (part, text) => {
        if (!isGeminiTextPart(part) || part.text.includes(text)) return
        return () => { part.text = `${part.text}\n\n${text}` }
      },
      (fn, text) => {
        const response = fn.response
        if (!isPlainObject(response)) return
        const stringField = typeof response.output === 'string' && response.output.length > 0
          ? 'output'
          : typeof response.error === 'string'
            ? 'error'
            : typeof response.output === 'string'
              ? 'output'
              : null
        if (stringField) {
          const current = response[stringField] as string
          if (current.includes(text)) return
          const next = `${current}\n\n${text}`
          if (stripTrailingInjectedSuffix(next) !== stripTrailingInjectedSuffix(current)) return
          return () => { response[stringField] = next }
        }
        const container = isPlainObject(response.error)
          ? response.error
          : isPlainObject(response.output)
            ? response.output
            : response.error === undefined && response.output === undefined
              ? response
              : null
        if (!container || container[GEMINI_MEMORY_CONTEXT_FIELD] !== undefined || !isInjectedMemoryBlock(text)) return
        return () => { container[GEMINI_MEMORY_CONTEXT_FIELD] = text }
      }
    )
  }
}
