import {
  lookupFailureMemoriesCore,
  normalizePortableProject,
  systemClock,
  type Clock,
  type MemoryBm25Store,
  type MemoryRecord
} from '@claude-memory/core'
import type {
  PersistedNamespaceSettings,
  SqliteSessionSuppressionStore,
  SqliteSettingsStore
} from './store-adapter.js'
import type { WireProvider } from './wire-types.js'
import { resolveArrivalDeadlineMs } from './wire-utils.js'

export const FAILURE_LOOKUP_BUDGET_CAP_MS = 50

export interface RunFailedBashLookupParams {
  store: MemoryBm25Store
  settingsStore: SqliteSettingsStore
  toolName: string
  command: string
  errorText: string
  cwd?: string
  project?: string
  sessionId?: string
  provider?: WireProvider
  sessionStore?: SqliteSessionSuppressionStore
  /** Memory IDs already injected in this session epoch (prevents repeat failure injections). */
  alreadyInjectedIds?: Iterable<string>
  signal?: AbortSignal
  /** Proxy arrival timestamp in epoch ms (`X-Memory-Request-Start-Ms`). */
  requestStartMs?: number
  /** Retrieval budget in ms measured from `requestStartMs` (`X-Memory-Retrieval-Budget-Ms`). */
  retrievalBudgetMs?: number
  clock?: Clock
}

export interface RunFailedBashLookupResult {
  context: string
  matchedIds: string[]
  records: MemoryRecord[]
  settings?: PersistedNamespaceSettings
  aborted?: boolean
  durationMs: number
}

export async function runFailedBashLookup(
  params: RunFailedBashLookupParams
): Promise<RunFailedBashLookupResult> {
  const clock = params.clock ?? systemClock
  const startedAt = clock.now()

  if (params.signal?.aborted) {
    return {
      context: '',
      matchedIds: [],
      records: [],
      aborted: true,
      durationMs: Math.max(0, clock.now() - startedAt)
    }
  }

  const deadline = resolveArrivalDeadlineMs(
    startedAt,
    params.requestStartMs,
    params.retrievalBudgetMs
  )
  if (deadline.exhausted) {
    return {
      context: '',
      matchedIds: [],
      records: [],
      aborted: true,
      durationMs: Math.max(0, clock.now() - startedAt)
    }
  }

  const effectiveDeadlineMs = deadline.deadlineMs

  const persisted = params.settingsStore.loadSettings()
  if (!persisted.autoInject) {
    return {
      context: '',
      matchedIds: [],
      records: [],
      settings: persisted,
      durationMs: Math.max(0, clock.now() - startedAt)
    }
  }

  let project: string | undefined
  let onlySharedScopes = true

  const projectInput =
    params.project && params.project.trim().length > 0 ? params.project.trim() : params.cwd
  if (projectInput) {
    const normalized = normalizePortableProject(projectInput)
    onlySharedScopes = normalized.scope === 'environment'
    project = normalized.project || undefined
  }

  const suppressedSet = new Set<string>()
  if (params.alreadyInjectedIds) {
    for (const id of params.alreadyInjectedIds) {
      if (id) suppressedSet.add(id)
    }
  }
  const windowSize = persisted.settings.recentlyInjectedWindow
  if (
    params.sessionId
    && params.sessionStore
    && persisted.settings.enableTopicSuppression
    && windowSize > 0
  ) {
    const session = params.sessionStore.load(
      params.sessionId,
      params.provider ?? params.sessionStore.provider
    )
    const ids = (session?.recentlyInjectedIds ?? []).slice(-windowSize)
    for (const id of ids) {
      if (id) suppressedSet.add(id)
    }
  }
  const suppressedIds = suppressedSet.size > 0 ? suppressedSet : undefined

  // Check arrival budget BEFORE starting BM25 search so expired budgets skip work cleanly.
  if (
    params.signal?.aborted
    || (effectiveDeadlineMs !== undefined && clock.now() >= effectiveDeadlineMs)
  ) {
    return {
      context: '',
      matchedIds: [],
      records: [],
      settings: persisted,
      aborted: true,
      durationMs: Math.max(0, clock.now() - startedAt)
    }
  }

  const result = await lookupFailureMemoriesCore(
    {
      payload: {
        tool_name: params.toolName,
        tool_input: { command: params.command },
        error: params.errorText
      },
      project,
      ancestorProjects: [],
      linkedWorkspaces: [],
      onlySharedScopes,
      suppressedIds,
      ...(params.sessionId ? { currentSessionId: params.sessionId } : {}),
      ...(params.signal ? { signal: params.signal } : {}),
      normalizeProject: (p: string) => normalizePortableProject(p).project || p
    },
    params.store,
    clock
  )

  // Once BM25 has already completed, only discard if the client aborted or the actual
  // arrival budget expired — never discard a finished cold-DB hit just because 50ms elapsed.
  if (
    params.signal?.aborted
    || (
      effectiveDeadlineMs !== undefined
      && clock.now() >= effectiveDeadlineMs
      && (result.records.length === 0 || !result.context)
    )
  ) {
    return {
      context: '',
      matchedIds: [],
      records: [],
      settings: persisted,
      aborted: true,
      durationMs: Math.max(0, clock.now() - startedAt)
    }
  }

  return {
    context: result.context ?? '',
    matchedIds: result.records.map(r => r.id),
    records: result.records,
    settings: persisted,
    durationMs: result.durationMs
  }
}
