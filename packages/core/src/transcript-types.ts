export interface CoreToolCall {
  id?: string
  name: string
  input?: unknown
  timestampMs?: number
  rawTimestamp?: string
  cwd?: string
}

export interface CoreToolResult {
  toolUseId?: string
  name?: string
  input?: unknown
  outputText?: string
  isError?: boolean
  metadata?: unknown
  timestampMs?: number
  rawTimestamp?: string
  cwd?: string
}

export interface CoreTranscriptMessage {
  role: 'user' | 'assistant'
  text: string
  timestampMs?: number
  rawTimestamp?: string
  cwd?: string
  toolCalls?: CoreToolCall[]
  toolResults?: CoreToolResult[]
}

export type CoreTranscriptEvent =
  | {
      type: 'user' | 'assistant'
      text: string
      timestampMs?: number
      rawTimestamp?: string
      cwd?: string
    }
  | {
      type: 'tool_call'
      name: string
      id?: string
      input?: unknown
      timestampMs?: number
      rawTimestamp?: string
      cwd?: string
    }
  | {
      type: 'tool_result'
      name?: string
      toolUseId?: string
      input?: unknown
      outputText?: string
      isError?: boolean
      metadata?: unknown
      timestampMs?: number
      rawTimestamp?: string
      cwd?: string
    }

export interface CoreTranscript {
  messages: CoreTranscriptMessage[]
  events: CoreTranscriptEvent[]
  toolCalls: CoreToolCall[]
  toolResults: CoreToolResult[]
  parseErrors: number
  hasRememberMarker?: boolean
}

export interface CoreTranscriptTurn {
  user: string
  assistant?: string
}

/**
 * Compute the event index to start incremental extraction from.
 *
 * Walks backward from the prior extraction boundary, counting user messages
 * until `overlapTurns` are found. Returns the index of the oldest overlap event.
 */
export function computeIncrementalStartIndex(
  events: ReadonlyArray<Pick<CoreTranscriptEvent, 'type'>>,
  priorEventCount: number,
  overlapTurns: number
): number {
  const boundary = Math.min(priorEventCount, events.length)
  if (boundary <= 0 || overlapTurns <= 0) return boundary

  let turnsFound = 0
  for (let i = boundary - 1; i >= 0; i -= 1) {
    if (events[i]?.type === 'user') {
      turnsFound += 1
      if (turnsFound >= overlapTurns) return i
    }
  }

  return 0
}
