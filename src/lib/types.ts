import path from 'path'
import {
  DEFAULT_LOCAL_EMBEDDING_DIM,
  EMBEDDING_DIM,
  SIMILARITY_THRESHOLDS
} from '@claude-memory/core'
import { CLAUDE_MEMORY_ROOT } from './paths.js'

export { DEFAULT_LOCAL_EMBEDDING_DIM, EMBEDDING_DIM, SIMILARITY_THRESHOLDS }

export type {
  BaseRecord,
  CommandRecord,
  DiagnosticContextResult,
  DiagnosticQueryInfo,
  DiagnosticSearchResults,
  DiscoveryRecord,
  ErrorRecord,
  ExclusionReason,
  ExtractionFailure,
  ExtractionRecordOutcome,
  ExtractionRecordSummary,
  HybridSearchParams,
  HybridSearchParamsBase,
  HybridSearchParamsWithDiagnostic,
  HybridSearchParamsWithoutDiagnostic,
  HybridSearchResult,
  InjectedMemoryEntry,
  InjectionBudgetConfig,
  InjectionConfig,
  InjectionPromptEntry,
  InjectionSessionRecord,
  InjectionStatus,
  MemoryRecord,
  MemoryStats,
  MemoryStatsSummary,
  MemoryWriteHintEvent,
  NearMissRecord,
  ProcedureRecord,
  RecordScope,
  RecordType,
  RecordVolatility,
  Relation,
  RelationKind,
  RetrievalActivity,
  RetrievalActivityBucket,
  RetrievalActivityPeriod,
  RetrievalEvent,
  ScoredRecord,
  SearchResult,
  StatsSnapshot,
  SuppressionDiagnostic,
  SuppressionMode,
  TokenUsage,
  TokenUsageActivity,
  TokenUsageBucket,
  TokenUsageEvent,
  TokenUsageSource,
  WarningRecord,
  WarningSeverity
} from '@claude-memory/core'

export type HookEvent = 'UserPromptSubmit' | 'SessionEnd' | 'PreCompact' | 'PostToolUse' | 'PostToolUseFailure'

export interface HookStatus {
  installed: boolean
  configured: string | null
  expected: string
}

export interface CommandStatus {
  installed: boolean
  modified: boolean
  path: string
}

export interface McpStatus {
  installed: boolean
  configured: string | null
  expected: string
}

export interface InstallationStatus {
  hooks: Record<HookEvent, HookStatus>
  commands: Record<string, CommandStatus>
  mcp: McpStatus
}

export interface HookInput {
  session_id: string
  transcript_path: string
  cwd: string
  permission_mode: string
  hook_event_name: string
}

export interface UserPromptSubmitInput extends HookInput {
  hook_event_name: 'UserPromptSubmit'
  prompt: string
}

export type PrePromptInput = Omit<UserPromptSubmitInput, 'transcript_path' | 'permission_mode'> & {
  transcript_path?: string
  permission_mode?: string
}

export interface SessionEndInput extends HookInput {
  hook_event_name: 'SessionEnd'
  reason: 'clear' | 'logout' | 'prompt_input_exit' | 'other'
}

export interface PreCompactInput extends HookInput {
  hook_event_name: 'PreCompact'
  trigger: 'manual' | 'auto'
}

export interface PostToolUseInput extends HookInput {
  hook_event_name: 'PostToolUse'
  prompt_id: string
  effort: string
  tool_name: string
  tool_input: unknown
  tool_response: unknown
  tool_use_id: string
  duration_ms: number
}

export interface PostToolUseFailureInput extends HookInput {
  hook_event_name: 'PostToolUseFailure'
  tool_name: string
  tool_input: unknown
  error?: string
  tool_response?: unknown
  tool_use_id?: string
  is_interrupt?: boolean
}

export type ExtractionHookInput = SessionEndInput | PreCompactInput

export interface Config {
  lancedb: {
    directory: string
    table: string
  }
  embeddings: {
    baseUrl: string
    model: string
    dimensions?: number
    apiKey?: string
    insecure?: boolean
    /**
     * Optional provider-routing hint passed through verbatim in the request body.
     * Ignored by servers that do not understand it (LM Studio, vLLM); used by
     * OpenRouter to pin or exclude upstream providers, e.g.
     * { order: ['SiliconFlow', 'Nebius'], allow_fallbacks: false }
     */
    provider?: Record<string, unknown>
  }
  extraction: {
    model: string
    maxTokens: number
  }
  injection: {
    maxRecords: number
    maxTokens: number
  }
  /** Optional sibling/related repo root paths that share project-scoped recall with this project. */
  linkedWorkspaces?: string[]
}

export const DEFAULT_CONFIG: Config = {
  lancedb: {
    directory: process.env.CC_MEMORIES_LANCEDB_DIR ?? path.join(CLAUDE_MEMORY_ROOT, 'lancedb'),
    table: process.env.CC_MEMORIES_COLLECTION ?? 'cc_memories'
  },
  embeddings: {
    baseUrl: process.env.CC_EMBEDDINGS_URL ?? 'http://127.0.0.1:1234/v1',
    model: process.env.CC_EMBEDDINGS_MODEL ?? 'text-embedding-qwen3-embedding-8b',
    apiKey: process.env.CC_EMBEDDINGS_API_KEY ?? undefined,
    insecure: process.env.CC_EMBEDDINGS_INSECURE === 'true' || undefined
  },
  extraction: {
    model: process.env.CC_EXTRACTION_MODEL ?? 'claude-sonnet-5-5',
    maxTokens: 128000
  },
  injection: {
    maxRecords: 5,
    maxTokens: 2000
  }
}

export function createConfig(overrides: Partial<Config> = {}): Config {
  return {
    lancedb: { ...DEFAULT_CONFIG.lancedb, ...overrides.lancedb },
    embeddings: { ...DEFAULT_CONFIG.embeddings, ...overrides.embeddings },
    extraction: { ...DEFAULT_CONFIG.extraction, ...overrides.extraction },
    injection: { ...DEFAULT_CONFIG.injection, ...overrides.injection },
    ...(overrides.linkedWorkspaces && overrides.linkedWorkspaces.length > 0
      ? { linkedWorkspaces: overrides.linkedWorkspaces }
      : {})
  }
}
