import type {
  ExtractionReview,
  ExtractionRun,
  InjectionPromptEntry,
  InjectionReview,
  InjectionSessionRecord,
  MaintenanceOperationInfo,
  MaintenanceRun,
  MaintenanceReview,
  MaintenanceSettings,
  MemoryRecord,
  MemoryStatsSummary,
  NearMissRecord,
  OperationResult,
  RecordType,
  RetrievalActivity,
  RetrievalActivityPeriod,
  RetrievalSettings,
  ScoredRecord,
  SearchResult,
  Settings,
  StatsSnapshot,
  TokenUsageActivity,
  TokenUsageSource
} from '@claude-memory/core'
export type {
  MaintenanceRunSummary,
  MaintenanceTrigger
} from '@claude-memory/core'
import { readSseStream } from './sse'

export type HookEvent = 'UserPromptSubmit' | 'SessionEnd' | 'PreCompact' | 'PostToolUse' | 'PostToolUseFailure'

export interface HookStatusEntry {
  installed: boolean
  configured: string | null
  expected: string
}

export interface CommandStatusEntry {
  installed: boolean
  modified: boolean
  path: string
}

export interface McpStatus {
  installed: boolean
  configured: string | null
  expected: string
}

export type {
  BaseRecord,
  CommandRecord,
  ConflictVerdict,
  DiscoveryRecord,
  ErrorRecord,
  ExclusionReason,
  ExtractionReview,
  ExtractionReviewIssue,
  ExtractionRun,
  InjectedMemoryEntry,
  InjectedMemoryVerdict,
  InjectionReview,
  InjectionStatus,
  MaintenanceAction,
  MaintenanceActionDetails,
  MaintenanceActionType,
  MaintenanceCandidateGroup,
  MaintenanceCandidateRecord,
  MaintenanceMergeRecord,
  MaintenanceOperationInfo,
  MaintenanceRun,
  MaintenanceProgress,
  MaintenanceReview,
  MaintenanceSettings,
  MemoryRecord,
  MemoryStats,
  MemoryStatsSummary,
  MissedMemory,
  NearMissRecord,
  OperationResult,
  ProcedureRecord,
  RecordType,
  RetrievalActivity,
  RetrievalActivityBucket,
  RetrievalActivityPeriod,
  RetrievalEvent,
  RetrievalSettings,
  ScoredRecord,
  SearchResult,
  Settings,
  StatsSnapshot,
  TokenUsageActivity,
  TokenUsageBucket,
  TokenUsageEvent,
  TokenUsageSource,
  WarningRecord,
  WarningSeverity
} from '@claude-memory/core'

export type SessionPromptEntry = InjectionPromptEntry
export type SessionRecord = InjectionSessionRecord

export interface SettingsDefaultsResponse {
  settings: Settings
  maintenance: MaintenanceSettings
}

export type StatsResponse = MemoryStatsSummary

export interface StatsHistoryBucket {
  start: number
  end: number
  snapshot: StatsSnapshot | null
}

export interface StatsHistoryResponse {
  period: RetrievalActivityPeriod
  buckets: StatsHistoryBucket[]
}

export interface MemoryListResponse {
  records: MemoryRecord[]
  count: number
  total: number
  offset: number
  limit: number
}

export interface ActionResponse {
  success: boolean
}

export interface RestoreMemoryResponse {
  success: boolean
  record: MemoryRecord | null
}

export interface HookStatusResponse {
  hooks: Record<HookEvent, HookStatusEntry>
}

export interface HookInstallResponse {
  success: boolean
  hooks: Record<HookEvent, HookStatusEntry>
}

export interface InstallationStatusResponse {
  hooks: Record<HookEvent, HookStatusEntry>
  commands: Record<string, CommandStatusEntry>
  mcp: McpStatus
}

export interface InstallationMutationResponse extends InstallationStatusResponse {
  success: boolean
}

export interface SearchResponse {
  query: string
  total: number
  results: SearchResult[]
}

export interface DiagnosticQueryInfo {
  semanticQuery: string
  keywordQueries: string[]
  effectivePrompt: string
  haikuUsed: boolean
}

export interface PreviewResponse {
  signals: {
    errors: string[]
    commands: string[]
    projectRoot?: string
    projectName?: string
  }
  results: SearchResult[]
  nearMisses?: NearMissRecord[]
  injected?: ScoredRecord[]
  injectedRecords: MemoryRecord[]
  context: string | null
  timedOut?: boolean
  queryInfo?: DiagnosticQueryInfo
}

export interface SessionsResponse {
  sessions: SessionRecord[]
  count: number
}

export interface MemoryTypesResponse {
  types: RecordType[]
}

export interface ExtractionListResponse {
  runs: ExtractionRun[]
  count: number
  total: number
  offset: number
  limit: number
}

export interface ExtractionRunResponse {
  run: ExtractionRun
  records: MemoryRecord[]
}

export type ExtractionWarningKind =
  | 'rate_limited'
  | 'auth'
  | 'internal_error'
  | 'record_store_failures'
  | 'high_failure_rate'
  | 'stalled'

export interface ExtractionWarning {
  id: ExtractionWarningKind
  severity: 'warning' | 'critical'
  title: string
  message: string
  count?: number
  latestRunId?: string
  latestTimestamp?: number
  details?: Record<string, unknown>
}

export interface ExtractionWarningsResponse {
  collection: string
  generatedAt: number
  window: {
    start: number
    end: number
    ms: number
  }
  thresholds: Record<string, number>
  summary: {
    analyzedRuns: number
    recentRuns: number
    inProgressCount: number
    inProgressLocksCollectionScoped: false
    stalledSuppressedByInProgress: boolean
    lastSuccessfulRun?: {
      runId: string
      timestamp: number
      status: 'completed' | 'partial'
    }
  }
  warnings: ExtractionWarning[]
}

export interface MaintenanceRunsListResponse {
  runs: MaintenanceRun[]
  count: number
  total: number
  offset: number
  limit: number
}

export interface MaintenanceRunResponse {
  run: MaintenanceRun
}

export interface MaintenanceOperationsResponse {
  operations: MaintenanceOperationInfo[]
}

export interface ApplySuggestionPayload {
  recordId: string
  action: 'new' | 'edit'
  targetFile: string
  diff: string
  overwrite?: boolean
}

export interface ApplySuggestionResponse {
  success: boolean
  recordId: string
  action: 'new' | 'edit'
  targetFile: string
  addedLines: number
}

export type ChatRole = 'user' | 'assistant'

export interface ChatMessage {
  role: ChatRole
  content: string
}

export interface ChatRequest {
  messages: ChatMessage[]
  project?: string
}

export type ChatToolName = 'search_memories' | 'create_memory' | 'update_memory' | 'delete_memories' | 'list_extractions' | 'get_extraction'

export interface ChatSearchResult {
  query: string
  count: number
  results: SearchResult[]
}

export interface ChatUpdateResult {
  id: string
  success: boolean
  updates: Partial<MemoryRecord>
  record?: MemoryRecord | null
  error?: string
}

export interface ChatDeleteResult {
  ids: string[]
  deleted: number
  missing: string[]
  error?: string
}

export interface ChatCreateResult {
  id: string
  success: boolean
  record: MemoryRecord
  error?: string
}

export interface ChatListExtractionsResult {
  runs: ExtractionRun[]
  count: number
  total: number
  offset: number
  limit: number
}

export interface ChatGetExtractionResult {
  run: ExtractionRun
  records?: MemoryRecord[]
  review?: ExtractionReview | null
  error?: string
}

export type ChatToolResult =
  | ChatSearchResult
  | ChatCreateResult
  | ChatUpdateResult
  | ChatDeleteResult
  | ChatListExtractionsResult
  | ChatGetExtractionResult
  | { error: string }

export type ChatStreamEvent =
  | { type: 'text'; text: string }
  | { type: 'tool_use'; id: string; name: ChatToolName; input: unknown }
  | { type: 'tool_result'; tool_use_id: string; name: ChatToolName; result: ChatToolResult; is_error?: boolean }
  | { type: 'done' }
  | { type: 'error'; error: string }

export class ApiError extends Error {
  status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options?.headers ?? {})
    },
    ...options
  })

  if (!response.ok) {
    const message = await response.text()
    throw new Error(message || `Request failed (${response.status})`)
  }

  return response.json() as Promise<T>
}

async function requestWithStatus<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options?.headers ?? {})
    },
    ...options
  })

  if (!response.ok) {
    const body = await response.text()
    const contentType = response.headers.get('Content-Type') ?? ''
    let message = body
    if (contentType.includes('application/json')) {
      try {
        const parsed = JSON.parse(body) as { error?: string }
        if (typeof parsed?.error === 'string') {
          message = parsed.error
        }
      } catch {
        // Fall back to raw text
      }
    }
    throw new ApiError(message || `Request failed (${response.status})`, response.status)
  }

  return response.json() as Promise<T>
}

export function fetchStats(): Promise<StatsResponse> {
  return request('/stats')
}

export function fetchRetrievalActivity(params: {
  period?: RetrievalActivityPeriod
  limit?: number
} = {}): Promise<RetrievalActivity> {
  const search = new URLSearchParams()
  if (params.period) search.set('period', params.period)
  if (typeof params.limit === 'number') search.set('limit', String(params.limit))
  const query = search.toString()
  return request(`/retrieval-activity${query ? `?${query}` : ''}`)
}

export function fetchTokenUsage(params: {
  period?: RetrievalActivityPeriod
  limit?: number
  source?: TokenUsageSource | 'all'
} = {}): Promise<TokenUsageActivity> {
  const search = new URLSearchParams()
  if (params.period) search.set('period', params.period)
  if (typeof params.limit === 'number') search.set('limit', String(params.limit))
  if (params.source) search.set('source', params.source)
  const query = search.toString()
  return request(`/token-usage${query ? `?${query}` : ''}`)
}

export function fetchStatsHistory(params: {
  period?: RetrievalActivityPeriod
  limit?: number
} = {}): Promise<StatsHistoryResponse> {
  const search = new URLSearchParams()
  if (params.period) search.set('period', params.period)
  if (typeof params.limit === 'number') search.set('limit', String(params.limit))
  const query = search.toString()
  return request(`/stats-history${query ? `?${query}` : ''}`)
}

export function fetchSettings(): Promise<Settings> {
  return request('/settings')
}

export function fetchSettingsDefaults(): Promise<SettingsDefaultsResponse> {
  return request('/settings/defaults')
}

export function updateSettings(settings: Partial<Settings>, options?: RequestInit): Promise<Settings> {
  return request('/settings', {
    method: 'PUT',
    body: JSON.stringify(settings),
    ...options
  })
}

export function updateSetting(setting: string, value: string | number): Promise<Settings> {
  return requestWithStatus('/settings', {
    method: 'PATCH',
    body: JSON.stringify({ setting, value })
  })
}

export function resetSettings(): Promise<Settings> {
  return request('/settings/reset', { method: 'POST' })
}

export function fetchHookStatus(): Promise<HookStatusResponse> {
  return requestWithStatus('/hooks/status')
}

export function installHooks(): Promise<HookInstallResponse> {
  return requestWithStatus('/hooks/install', { method: 'POST' })
}

export function uninstallHooks(): Promise<HookInstallResponse> {
  return requestWithStatus('/hooks/uninstall', { method: 'POST' })
}

export function fetchInstallationStatus(): Promise<InstallationStatusResponse> {
  return requestWithStatus('/installation/status')
}

export function installAll(): Promise<InstallationMutationResponse> {
  return requestWithStatus('/installation/install', { method: 'POST' })
}

export function uninstallAll(): Promise<InstallationMutationResponse> {
  return requestWithStatus('/installation/uninstall', { method: 'POST' })
}

export function fetchMemories(params: {
  limit?: number
  offset?: number
  type?: RecordType
  project?: string
  deprecated?: boolean
} = {}): Promise<MemoryListResponse> {
  const search = new URLSearchParams()

  if (typeof params.limit === 'number') search.set('limit', String(params.limit))
  if (typeof params.offset === 'number') search.set('offset', String(params.offset))
  if (params.type) search.set('type', params.type)
  if (params.project) search.set('project', params.project)
  if (params.deprecated) search.set('deprecated', 'true')

  const query = search.toString()
  return request(`/memories${query ? `?${query}` : ''}`)
}

export function fetchMemory(id: string): Promise<MemoryRecord> {
  return request(`/memories/${id}`)
}

export function deleteMemory(id: string): Promise<ActionResponse> {
  return request(`/memories/${id}`, { method: 'DELETE' })
}

export function restoreMemory(id: string): Promise<RestoreMemoryResponse> {
  return requestWithStatus(`/memories/${encodeURIComponent(id)}/restore`, { method: 'POST' })
}

export function resetCollection(): Promise<ActionResponse> {
  return request('/reset-collection', { method: 'POST' })
}

export function searchMemories(params: {
  query: string
  limit?: number
  offset?: number
  type?: RecordType
  project?: string
  deprecated?: boolean
}): Promise<SearchResponse> {
  const search = new URLSearchParams({ q: params.query })
  if (typeof params.limit === 'number') search.set('limit', String(params.limit))
  if (typeof params.offset === 'number') search.set('offset', String(params.offset))
  if (params.type) search.set('type', params.type)
  if (params.project) search.set('project', params.project)
  if (params.deprecated) search.set('deprecated', 'true')
  return request(`/search?${search.toString()}`)
}

export function previewContext(payload: {
  prompt: string
  cwd?: string
  settings?: Partial<RetrievalSettings>
  diagnostic?: boolean
}): Promise<PreviewResponse> {
  return request('/preview', {
    method: 'POST',
    body: JSON.stringify(payload)
  })
}

export function fetchSessions(): Promise<SessionsResponse> {
  return request('/sessions')
}

export async function fetchMemoryTypes(): Promise<RecordType[]> {
  const response = await request<MemoryTypesResponse>('/memory-types')
  return response.types
}

export function fetchExtractions(params: {
  limit?: number
  offset?: number
  sessionId?: string
} = {}): Promise<ExtractionListResponse> {
  const search = new URLSearchParams()
  if (typeof params.limit === 'number') search.set('limit', String(params.limit))
  if (typeof params.offset === 'number') search.set('offset', String(params.offset))
  if (params.sessionId) search.set('sessionId', params.sessionId)
  const query = search.toString()
  return request(`/extractions${query ? `?${query}` : ''}`)
}

export function fetchExtractionRun(runId: string): Promise<ExtractionRunResponse> {
  return request(`/extractions/${runId}`)
}

export function fetchExtractionWarnings(): Promise<ExtractionWarningsResponse> {
  return request('/extractions/warnings')
}

export function deleteExtractionRun(runId: string): Promise<ActionResponse> {
  return request(`/extractions/${runId}`, { method: 'DELETE' })
}

export interface InProgressExtraction {
  sessionId: string
  pid: number
  startedAt: number
  elapsedMs: number
}

export function fetchInProgressExtractions(): Promise<{ inProgress: InProgressExtraction[] }> {
  return request('/extractions/in-progress')
}

export function fetchMaintenanceRuns(params: {
  limit?: number
  offset?: number
} = {}): Promise<MaintenanceRunsListResponse> {
  const search = new URLSearchParams()
  if (typeof params.limit === 'number') search.set('limit', String(params.limit))
  if (typeof params.offset === 'number') search.set('offset', String(params.offset))
  const query = search.toString()
  return request(`/maintenance/runs${query ? `?${query}` : ''}`)
}

export function fetchMaintenanceRun(runId: string): Promise<MaintenanceRunResponse> {
  return request(`/maintenance/runs/${runId}`)
}

export function fetchLastMaintenanceRun(): Promise<MaintenanceRunResponse> {
  return request('/maintenance/runs/last')
}

export function deleteMaintenanceRun(runId: string): Promise<ActionResponse> {
  return request(`/maintenance/runs/${runId}`, { method: 'DELETE' })
}

export async function fetchExtractionReview(runId: string): Promise<ExtractionReview | null> {
  const response = await fetch(`/api/extractions/${runId}/review`)
  if (response.status === 404) return null
  if (!response.ok) {
    const message = await response.text()
    throw new Error(message || `Request failed (${response.status})`)
  }
  return response.json() as Promise<ExtractionReview>
}

export function runExtractionReview(runId: string): Promise<ExtractionReview> {
  return request(`/extractions/${runId}/review`, { method: 'POST' })
}

export async function fetchInjectionReview(sessionId: string): Promise<InjectionReview | null> {
  const response = await fetch(`/api/sessions/${sessionId}/review`)
  if (response.status === 404) return null
  if (!response.ok) {
    const message = await response.text()
    throw new Error(message || `Request failed (${response.status})`)
  }
  return response.json() as Promise<InjectionReview>
}

export function runInjectionReview(sessionId: string): Promise<InjectionReview> {
  return request(`/sessions/${sessionId}/review`, { method: 'POST' })
}

export function fetchMaintenanceOperations(): Promise<MaintenanceOperationsResponse> {
  return request('/maintenance/operations')
}

export function runMaintenance(operation: string, dryRun: boolean): Promise<OperationResult> {
  return request('/maintenance/run', {
    method: 'POST',
    body: JSON.stringify({ operation, dryRun })
  })
}

export async function fetchMaintenanceReview(
  operation: string,
  resultId: string
): Promise<MaintenanceReview | null> {
  const response = await fetch(`/api/maintenance/${operation}/review/${resultId}`)
  if (response.status === 404) return null
  if (!response.ok) {
    throw new Error(await response.text() || `Request failed (${response.status})`)
  }
  return response.json() as Promise<MaintenanceReview>
}

export function runMaintenanceReview(
  operation: string,
  result: OperationResult
): Promise<MaintenanceReview> {
  return request(`/maintenance/${operation}/review`, {
    method: 'POST',
    body: JSON.stringify({ result })
  })
}

export function runAllMaintenance(dryRun: boolean): Promise<OperationResult[]> {
  return request('/maintenance/run-all', {
    method: 'POST',
    body: JSON.stringify({ dryRun })
  })
}

export function applyMaintenanceSuggestion(payload: ApplySuggestionPayload): Promise<ApplySuggestionResponse> {
  return requestWithStatus('/maintenance/suggestions/apply', {
    method: 'POST',
    body: JSON.stringify(payload)
  })
}

export function fetchDeprecatedCount(): Promise<{ count: number }> {
  return request('/maintenance/deprecated-count')
}

export function purgeDeprecated(): Promise<{ deleted: number }> {
  return request('/maintenance/purge-deprecated', { method: 'POST' })
}

export async function streamChat(
  payload: ChatRequest,
  options: { onEvent: (event: ChatStreamEvent) => void; signal?: AbortSignal }
): Promise<void> {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal: options.signal
  })

  if (!response.ok) {
    const message = await response.text()
    throw new Error(message || `Request failed (${response.status})`)
  }

  const contentType = response.headers.get('Content-Type') ?? ''
  if (!contentType.includes('text/event-stream')) {
    const message = await response.text()
    throw new Error(message || 'Expected streaming response')
  }

  if (!response.body) {
    throw new Error('Streaming response body missing')
  }

  await readSseStream(response.body, message => {
    const payloadText = message.data
    if (!payloadText) return
    if (payloadText === '[DONE]') {
      options.onEvent({ type: 'done' })
      return
    }

    let parsed: unknown
    try {
      parsed = JSON.parse(payloadText)
    } catch {
      throw new Error('Failed to parse stream payload')
    }

    const name = message.event
    if (!name) return

    if (name === 'text') {
      const text = (parsed as { text?: string })?.text ?? ''
      if (text) options.onEvent({ type: 'text', text })
      return
    }

    if (name === 'tool_use') {
      const data = parsed as { id?: string; name?: ChatToolName; input?: unknown }
      if (data.id && data.name) {
        options.onEvent({ type: 'tool_use', id: data.id, name: data.name, input: data.input })
      }
      return
    }

    if (name === 'tool_result') {
      const data = parsed as { tool_use_id?: string; name?: ChatToolName; result?: ChatToolResult; is_error?: boolean }
      if (data.tool_use_id && data.name) {
        options.onEvent({
          type: 'tool_result',
          tool_use_id: data.tool_use_id,
          name: data.name,
          result: data.result ?? { error: 'Empty tool result' },
          is_error: data.is_error
        })
      }
      return
    }

    if (name === 'done') {
      options.onEvent({ type: 'done' })
      return
    }

    if (name === 'error') {
      const error = (parsed as { error?: string })?.error ?? 'Chat error'
      options.onEvent({ type: 'error', error })
    }
  })
}
