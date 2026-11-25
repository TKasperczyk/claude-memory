import type { PortableProject, TranscriptContextTurn } from '@claude-memory/core'

export type WireProvider = 'anthropic' | 'openai'

export type PrepareMode = 'full' | 'replay_only' | 'compaction'

export type ParsedTurnKind = 'prompt' | 'failure' | 'replay' | 'noop' | 'compaction'

export interface ParsedAnchor {
  anchorKey: string
  occurrenceIdx: number
}

export interface ParsedPromptInfo {
  cleanText: string
  rawText: string
  occurrenceIdx: number
  anchorKey: string
  turns: TranscriptContextTurn[]
}

export interface ParsedFailureInfo {
  toolUseId: string
  toolName: string
  command: string
  errorText: string
  anchorKey: string
}

export interface ParsedWireRequest {
  eligible: boolean
  provider: WireProvider
  kind: ParsedTurnKind
  isCompactionRequest: boolean
  isPostCompaction?: boolean
  isDeltaMode: boolean
  previousResponseId?: string
  sessionId: string | null
  cwd?: string
  portableProject: PortableProject
  prompt?: ParsedPromptInfo
  failure?: ParsedFailureInfo
  anchorsInRequest: ParsedAnchor[]
  itemCount: number
  progressBytes: number
}
