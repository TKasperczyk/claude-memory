import { describe, expect, it } from 'vitest'
import {
  CROSS_SCOPE_RECONCILE_THRESHOLD,
  RECONCILE_SYSTEM_PROMPT,
  describeRecordForReconcile,
  ingestExtractedRecords,
  type CommandRecord,
  type DiscoveryRecord,
  type EmbeddingClient,
  type IngestExtractedRecordsSettings,
  type LlmCompletionRequest,
  type LlmTransport,
  type MemoryRecord,
  type MemoryScalarPatch,
  type MemoryStore,
  type WriteReconciliationAction
} from '../src/index.js'
import { isSameScopeAndProject, shouldWidenTargetToSharedScope } from '../src/ingest.js'

const REPO_A = 'repo:alpha'
const REPO_B = 'repo:beta'
const WHAT = 'pnpm install --frozen-lockfile needs network access to the registry mirror'
const SIMILARITY = 0.9

function discovery(id: string, scope: MemoryRecord['scope'], project = '', extra: Partial<DiscoveryRecord> = {}): DiscoveryRecord {
  return {
    id,
    type: 'discovery',
    what: WHAT,
    where: 'registry mirror',
    evidence: 'observed',
    confidence: 'verified',
    scope,
    project,
    embedding: [1, 0],
    ...extra
  }
}

const embedder: EmbeddingClient = { dimensions: 2, embed: async texts => texts.map(() => [1, 0]) }

const reconcileSettings: IngestExtractedRecordsSettings = {
  enableWriteReconciliation: true,
  writeReconciliationThreshold: 0.7,
  extractionDedupThreshold: 0.85
}

function createStore(neighbors: MemoryRecord[], patchResult = 1) {
  const calls: Array<
    | { op: 'find'; options: unknown }
    | { op: 'insert'; id: string }
    | { op: 'update'; id: string; updates: Partial<MemoryRecord> }
    | { op: 'patch'; ids: string[]; patch: MemoryScalarPatch }
  > = []
  const store = {
    findSimilarToRecord: async (_record: MemoryRecord, _threshold: number, _limit: number, options: unknown) => {
      calls.push({ op: 'find', options })
      return neighbors.map(record => ({ record, similarity: SIMILARITY }))
    },
    getById: async (id: string) => neighbors.find(n => n.id === id) ?? null,
    insert: async (record: MemoryRecord) => { calls.push({ op: 'insert', id: record.id }) },
    update: async (id: string, updates: Partial<MemoryRecord>) => {
      calls.push({ op: 'update', id, updates })
      return true
    },
    patchMany: async (ids: string[], patch: MemoryScalarPatch) => {
      calls.push({ op: 'patch', ids, patch })
      return patchResult
    }
  }
  return { store: store as unknown as MemoryStore, calls }
}

function createLlm(action: WriteReconciliationAction, mergedUpdates?: Record<string, unknown>) {
  const requests: LlmCompletionRequest[] = []
  const llm: LlmTransport = {
    complete: async req => {
      requests.push(req)
      return {
        toolUse: {
          name: 'emit_reconciliation_decision',
          input: { action, targetIndex: 0, reason: 'same fact', ...(mergedUpdates ? { mergedUpdates } : {}) }
        },
        usage: { inputTokens: 1, outputTokens: 1, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
      }
    }
  }
  return { llm, requests }
}

async function ingest(
  incoming: MemoryRecord,
  neighbors: MemoryRecord[],
  options: { action?: WriteReconciliationAction; mergedUpdates?: Record<string, unknown>; observedProjects?: string[]; settings?: IngestExtractedRecordsSettings; patchResult?: number } = {}
) {
  const { store, calls } = createStore(neighbors, options.patchResult)
  const reconciler = options.action ? createLlm(options.action, options.mergedUpdates) : undefined
  const result = await ingestExtractedRecords(
    { records: [incoming], observedProjects: options.observedProjects, settings: options.settings ?? reconcileSettings },
    { store, embedder, llm: reconciler?.llm, clock: { now: () => 5000 } }
  )
  return { result, calls, requests: reconciler?.requests ?? [] }
}

const widenPatch = (scope: 'environment' | 'global') => ({ op: 'patch', ids: ['target'], patch: { scope, project: '' } })

describe('scope helpers', () => {
  it('compares normalized scope and resolved project', () => {
    expect(isSameScopeAndProject(discovery('a', undefined, REPO_A), discovery('b', 'project', REPO_A))).toBe(true)
    expect(isSameScopeAndProject(discovery('a', 'project', REPO_A), discovery('b', 'project', REPO_B))).toBe(false)
    expect(isSameScopeAndProject(discovery('a', 'environment'), discovery('b', 'project', REPO_A))).toBe(false)
    expect(isSameScopeAndProject(discovery('a', 'environment'), discovery('b', 'global'))).toBe(false)
  })

  it('widens a project target to the incoming shared scope only with evidence from outside its repo', () => {
    const env = discovery('in', 'environment')
    const global = discovery('in', 'global')
    const target = discovery('t', 'project', REPO_A)
    expect(shouldWidenTargetToSharedScope(env, target, [REPO_B])).toBe('environment')
    expect(shouldWidenTargetToSharedScope(global, target, [REPO_B])).toBe('global')
    expect(shouldWidenTargetToSharedScope(env, target, [REPO_A])).toBeNull()
    expect(shouldWidenTargetToSharedScope(env, target, [REPO_B, REPO_A])).toBeNull()
    expect(shouldWidenTargetToSharedScope(env, target, [])).toBeNull()
    expect(shouldWidenTargetToSharedScope(env, target)).toBeNull()
    expect(shouldWidenTargetToSharedScope(discovery('in', 'project', REPO_B), target, [REPO_B])).toBeNull()
    expect(shouldWidenTargetToSharedScope(env, discovery('t', 'global'), [REPO_B])).toBeNull()
  })
})

describe('ingestExtractedRecords cross-scope reconciliation', () => {
  const envIncoming = discovery('incoming', 'environment')
  const projectTarget = discovery('target', 'project', REPO_A)

  it('requests shared-scope neighbors for write reconciliation', async () => {
    const { calls } = await ingest(envIncoming, [], { action: 'ADD' })
    expect(calls[0]).toEqual({
      op: 'find',
      options: { excludeId: undefined, crossType: true, includeSharedScopes: true, crossScopeThreshold: 0.8 }
    })
  })

  it('never deterministically folds an identical record across scopes when the LLM is unavailable', async () => {
    const { result, calls } = await ingest(envIncoming, [projectTarget])
    expect(result.inserted).toBe(1)
    expect(calls.map(c => c.op)).toEqual(['find', 'insert'])
  })

  it('sends identical cross-scope matches to the LLM instead of skipping them deterministically', async () => {
    const { requests } = await ingest(discovery('incoming', 'project', REPO_A), [discovery('target', 'environment')], {
      action: 'NOOP',
      observedProjects: [REPO_A]
    })
    expect(requests).toHaveLength(1)
  })

  it('still skips identical same-scope duplicates deterministically', async () => {
    const { result, requests } = await ingest(discovery('incoming', 'project', REPO_A), [projectTarget], {
      action: 'ADD',
      observedProjects: [REPO_A]
    })
    expect(result.skipped).toBe(1)
    expect(requests).toHaveLength(0)
  })

  it('does not dedup across scopes when write reconciliation is disabled', async () => {
    const { result } = await ingest(envIncoming, [projectTarget], {
      settings: { ...reconcileSettings, enableWriteReconciliation: false }
    })
    expect(result.inserted).toBe(1)
    expect(result.skipped).toBe(0)
  })

  for (const scope of ['environment', 'global'] as const) {
    const incoming = discovery('incoming', scope)

    it(`widens a project target to ${scope} in place on NOOP observed only in other repos`, async () => {
      const { result, calls, requests } = await ingest(incoming, [projectTarget], { action: 'NOOP', observedProjects: [REPO_B] })
      expect(calls.filter(c => c.op !== 'find')).toEqual([widenPatch(scope)])
      expect(result).toMatchObject({ updated: 1, skipped: 0, updatedIds: ['target'] })
      expect(result.recordOutcomes[0]).toMatchObject({ outcome: 'updated', storedRecordId: 'target' })
      expect(requests[0].messages[0].content).toContain(`"observedIn":"${REPO_B}"`)
    })

    it(`keeps the project target on ${scope} NOOP when the session touched its repo or no repo`, async () => {
      const cases: Array<[string[] | undefined, string]> = [
        [[REPO_A], REPO_A],
        [[REPO_B, REPO_A], `${REPO_B}, ${REPO_A}`],
        [undefined, 'catch-all']
      ]
      for (const [observedProjects, observedIn] of cases) {
        const { result, calls, requests } = await ingest(incoming, [projectTarget], { action: 'NOOP', observedProjects })
        expect(result.skipped).toBe(1)
        expect(calls.some(c => c.op === 'patch' || c.op === 'update')).toBe(false)
        expect(requests[0].messages[0].content).toContain(`"observedIn":"${observedIn}"`)
      }
    })

    it(`applies ${scope} UPDATE text edits and widens only when observed outside the target repo`, async () => {
      const mergedUpdates = { evidence: 'seen in two repos' }
      const textUpdate = { op: 'update', id: 'target', updates: { ...mergedUpdates, lastUsed: 5000 } }

      const elsewhere = await ingest(incoming, [projectTarget], { action: 'UPDATE', mergedUpdates, observedProjects: [REPO_B] })
      expect(elsewhere.calls.filter(c => c.op !== 'find')).toEqual([textUpdate, widenPatch(scope)])
      expect(elsewhere.result.updated).toBe(1)

      const sameRepo = await ingest(incoming, [projectTarget], { action: 'UPDATE', mergedUpdates, observedProjects: [REPO_A] })
      expect(sameRepo.calls.filter(c => c.op !== 'find')).toEqual([textUpdate])
      expect(sameRepo.result.updated).toBe(1)
    })
  }

  it('never copies deterministic fields across scopes on a cross-scope UPDATE', async () => {
    const command = (id: string, scope: MemoryRecord['scope'], project: string, cwd: string, intent: string): CommandRecord => ({
      id,
      type: 'command',
      command: 'pnpm install --frozen-lockfile',
      exitCode: 0,
      outcome: 'success',
      scope,
      project,
      context: { project, cwd, intent },
      sourceExcerpt: 'pnpm install',
      embedding: [1, 0]
    })
    const target = command('target', 'project', REPO_A, '/mnt/Programming/alpha', 'install alpha deps')
    const incoming = command('incoming', 'environment', '', '/home/luthriel', 'install from home')
    const { calls } = await ingest(incoming, [target], {
      action: 'UPDATE',
      mergedUpdates: { resolution: 'use the registry mirror' }
    })
    expect(calls.filter(c => c.op !== 'find')).toEqual([
      { op: 'update', id: 'target', updates: { resolution: 'use the registry mirror', lastUsed: 5000 } }
    ])
  })

  it('never narrows a shared target when project-scoped incoming updates it', async () => {
    const { calls } = await ingest(discovery('incoming', 'project', REPO_A), [discovery('target', 'environment')], {
      action: 'UPDATE',
      mergedUpdates: { evidence: 'also true in alpha' },
      observedProjects: [REPO_A]
    })
    const writes = calls.filter(c => c.op !== 'find')
    expect(writes).toHaveLength(1)
    expect(writes[0]).toMatchObject({ op: 'update', id: 'target' })
    const updates = (writes[0] as { updates: Partial<MemoryRecord> }).updates
    expect(updates.scope).toBeUndefined()
    expect(updates.project).toBeUndefined()
  })

  it('reports a failed outcome when the widened target disappeared', async () => {
    const { result } = await ingest(envIncoming, [projectTarget], { action: 'NOOP', observedProjects: [REPO_B], patchResult: 0 })
    expect(result.failed).toBe(1)
    expect(result.recordOutcomes[0]).toMatchObject({ outcome: 'failed', storeError: 'record disappeared during scope widening' })
  })

  it('preserves long discovery clauses beyond 280 chars in the write-reconciliation prompt', async () => {
    const tailClause = 'Planned fix: replace the hardcoded display name in context-build.ts'
    const longTarget: DiscoveryRecord = {
      ...discovery('long-target', 'project', REPO_A),
      what: `${'Background diagnostic details about frame anomaly handling. '.repeat(9)}${tailClause}`
    }
    const { requests } = await ingest(discovery('incoming-update', 'project', REPO_A), [longTarget], {
      action: 'NOOP',
      observedProjects: [REPO_A]
    })
    expect(requests).toHaveLength(1)
    expect(requests[0].messages[0].content).toContain(tailClause)
  })
})

describe('reconcile prompt', () => {
  it('describes cross-scope neighbors and restricts SUPERSEDE to contradiction', () => {
    expect(RECONCILE_SYSTEM_PROMPT).not.toContain('in the same project/environment/global scope')
    expect(RECONCILE_SYSTEM_PROMPT).toContain('Neighbors may come from project, environment, or global scope')
    expect(RECONCILE_SYSTEM_PROMPT).toContain('high-similarity project-scoped neighbors from any project')
    expect(RECONCILE_SYSTEM_PROMPT).toContain('Judge sameness and contradiction only')
    expect(RECONCILE_SYSTEM_PROMPT).toContain('Never use SUPERSEDE merely because INCOMING has a different scope or project')
    expect(CROSS_SCOPE_RECONCILE_THRESHOLD).toBe(0.8)
  })

  it('includes observedIn only when given', () => {
    expect(describeRecordForReconcile(discovery('x', 'environment'), { observedIn: REPO_B })).toContain(`"observedIn":"${REPO_B}"`)
    expect(describeRecordForReconcile(discovery('x', 'environment'))).not.toContain('observedIn')
  })
})
