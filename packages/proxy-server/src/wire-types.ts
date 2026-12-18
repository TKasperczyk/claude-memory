import type { PortableProject, TranscriptContextTurn } from '@claude-memory/core'

export const DEFAULT_WIRE_PATHS = {
  anthropic: '/v1/messages',
  openai: '/codex/responses',
  google: '/v1beta/models/gemini:streamGenerateContent'
} as const

export type WireProvider = keyof typeof DEFAULT_WIRE_PATHS

export function isWireProvider(value: unknown): value is WireProvider {
  return typeof value === 'string' && Object.hasOwn(DEFAULT_WIRE_PATHS, value)
}

export type PrepareMode = 'full' | 'replay_only' | 'compaction'

export type ParsedTurnKind = 'prompt' | 'failure' | 'replay' | 'noop' | 'compaction'

export interface ParsedAnchor {
  anchorKey: string
  occurrenceIdx: number
}

export interface ParsedPromptInfo {
  cleanText: string
  rawText: string
  /** Wrapper-stripped prompt derived from complete native parts (never used for anchor hashing). */
  viewText?: string
  /** True iff the complete native user parts constitute a standalone Varde peer coordination message. */
  isPeerMessage?: boolean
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

export type CompactionKind = 'full' | 'head'

export interface ParsedWireRequest {
  eligible: boolean
  provider: WireProvider
  kind: ParsedTurnKind
  isCompactionRequest: boolean
  /** Distinguishes full-history compaction from head/partial compaction that retains recent turns verbatim. */
  compactionKind?: CompactionKind
  /** True iff the request starts with a retained-tail head-compaction continuation summary. */
  isRetainedTailContinuation?: boolean
  isPostCompaction?: boolean
  /** True iff this wire turn is an internal helper/side-turn that `/observe` should ignore. */
  skipObserve?: boolean
  isDeltaMode: boolean
  previousResponseId?: string
  sessionId: string | null
  cwd?: string
  projectSlug?: string
  portableProject: PortableProject
  prompt?: ParsedPromptInfo
  failure?: ParsedFailureInfo
  anchorsInRequest: ParsedAnchor[]
  itemCount: number
  progressBytes: number
}
