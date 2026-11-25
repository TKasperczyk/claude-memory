import { describe, expect, it } from 'vitest'
import {
  applyMemoryUpdateCore,
  completeWithTool,
  deprecateMemoryCore,
  fuseHybridSearchCandidates,
  interleaveKeywordBatches,
  matchesMemoryFilter,
  normalizeMemoryFilter,
  normalizePortableProject,
  recordLlmUsage,
  resolveHybridSearchConfig,
  restoreMemoryCore,
  type CommandRecord,
  type DiscoveryRecord,
  type LlmTransport,
  type MemoryRecord,
  type MemoryScalarPatch,
  type MemoryStore,
  type TokenUsageEvent
} from '../src/index.js'

function makeDiscovery(id: string, overrides: Partial<DiscoveryRecord> = {}): DiscoveryRecord {
  return {
    id,
    type: 'discovery',
    what: `Fact ${id}`,
    where: 'src/index.ts',
    evidence: 'verified in test',
    confidence: 'verified',
    scope: 'project',
    project: 'repo:alpha',
    timestamp: 1000,
    deprecated: false,
    ...overrides
  }
}

describe('hybrid-search fusion and filter semantics', () => {
  it('normalizes and evaluates MemoryFilterOptions consistently across scopes, types, and timestamps', () => {
    const proj = makeDiscovery('p1', { project: 'repo:alpha', scope: 'project', timestamp: 500 })
    const ancestor = makeDiscovery('p2', { project: 'repo:parent', scope: 'project', timestamp: 500 })
    const linked = makeDiscovery('p3', { project: 'repo:linked', scope: 'project', timestamp: 500 })
    const globalRec = makeDiscovery('g1', { project: '', scope: 'global', timestamp: 500 })
    const envRec = makeDiscovery('e1', { project: '', scope: 'environment', timestamp: 500 })
    const otherProj = makeDiscovery('o1', { project: 'repo:other', scope: 'project', timestamp: 500 })
    const depRec = makeDiscovery('d1', { project: 'repo:alpha', deprecated: true, timestamp: 500 })
    const futureRec = makeDiscovery('f1', { project: 'repo:alpha', timestamp: 2000 })

    const projectFilter = normalizeMemoryFilter({
      project: 'repo:alpha',
      ancestorProjects: ['repo:parent'],
      linkedWorkspaces: ['repo:linked'],
      includeGlobal: true,
      excludeDeprecated: true,
      maxTimestamp: 1000
    })

    expect(matchesMemoryFilter(proj, projectFilter)).toBe(true)
    expect(matchesMemoryFilter(ancestor, projectFilter)).toBe(true)
    expect(matchesMemoryFilter(linked, projectFilter)).toBe(true)
    expect(matchesMemoryFilter(globalRec, projectFilter)).toBe(true)
    expect(matchesMemoryFilter(envRec, projectFilter)).toBe(true)
    expect(matchesMemoryFilter(otherProj, projectFilter)).toBe(false)
    expect(matchesMemoryFilter(depRec, projectFilter)).toBe(false)
    expect(matchesMemoryFilter(futureRec, projectFilter)).toBe(false)

    const sharedOnly = normalizeMemoryFilter({ onlySharedScopes: true })
    expect(matchesMemoryFilter(globalRec, sharedOnly)).toBe(true)
    expect(matchesMemoryFilter(envRec, sharedOnly)).toBe(true)
    expect(matchesMemoryFilter(proj, sharedOnly)).toBe(false)
  })

  it('interleaves multi-needle keyword batches round-robin and fuses keyword + vector scores with diagnostics', () => {
    const a = makeDiscovery('a', { retrievalCount: 10, usageCount: 8 })
    const b = makeDiscovery('b', { retrievalCount: 10, usageCount: 0 })
    const c = makeDiscovery('c')
    const miss = makeDiscovery('miss')

    const interleaved = interleaveKeywordBatches(
      [
        [{ record: a, bm25Score: 4 }, { record: c, bm25Score: 2 }],
        [{ record: b, bm25Score: 5 }, { record: a, bm25Score: 6 }]
      ],
      3
    )
    expect(interleaved.map(x => x.record.id)).toEqual(['a', 'b', 'c'])
    expect(interleaved[0]?.bm25Score).toBe(6)

    const cfg = resolveHybridSearchConfig({
      query: 'test',
      keywordQueries: ['k1', 'k2'],
      limit: 2,
      minSimilarity: 0.4,
      minScore: 0.5,
      diagnostic: true
    })
    expect(cfg.perNeedleLimit).toBeGreaterThan(0)

    const diag = fuseHybridSearchCandidates({
      keywordBatches: [
        [{ record: a, bm25Score: 4 }],
        [{ record: b, bm25Score: 5 }]
      ],
      vectorCandidates: [
        { record: a, similarity: 0.8 },
        { record: b, similarity: 0.8 },
        { record: c, similarity: 0.5 },
        { record: miss, similarity: 0.2 }
      ],
      limit: 2,
      minSimilarity: 0.4,
      minScore: 0.5,
      diagnostic: true
    })

    expect(diag.qualified.map(r => r.record.id)).toEqual(['a', 'b'])
    expect(diag.qualified[0]!.score).toBeGreaterThan(diag.qualified[1]!.score)
    const missIds = diag.nearMisses.map(m => m.record.record.id)
    expect(missIds).toContain('c')
    expect(missIds).toContain('miss')
  })
})

describe('record-mutations unified update/deprecate/restore pipeline', () => {
  function createInMemoryStore(initial: MemoryRecord[]) {
    const map = new Map<string, MemoryRecord>(initial.map(r => [r.id, { ...r }]))
    const patchCalls: Array<{ ids: string[]; patch: MemoryScalarPatch }> = []

    const store = {
      getById: async (id: string) => map.get(id) ?? null,
      update: async (id: string, updates: Partial<MemoryRecord>) => {
        const cur = map.get(id)
        if (!cur) return false
        map.set(id, { ...cur, ...updates } as MemoryRecord)
        return true
      },
      patchMany: async (ids: string[], patch: MemoryScalarPatch) => {
        patchCalls.push({ ids, patch })
        let count = 0
        for (const id of ids) {
          const cur = map.get(id)
          if (!cur) continue
          const next = { ...cur } as Record<string, unknown>
          for (const [k, v] of Object.entries(patch)) {
            if (v === null) delete next[k]
            else if (v !== undefined) next[k] = v
          }
          map.set(id, next as unknown as MemoryRecord)
          count += 1
        }
        return count
      }
    } as unknown as MemoryStore

    return { store, map, patchCalls }
  }

  it('validates, updates, deprecates, and restores records with typed error codes', async () => {
    const rec: CommandRecord = {
      id: '11111111-1111-4111-8111-111111111111',
      type: 'command',
      command: 'pnpm test',
      exitCode: 0,
      outcome: 'success',
      scope: 'project',
      project: 'repo:alpha',
      context: { project: 'repo:alpha', cwd: '/repo', intent: 'run tests' },
      deprecated: false
    }
    const { store, map, patchCalls } = createInMemoryStore([rec])

    // Reject type change when rejectTypeChange is enabled
    const badType = await applyMemoryUpdateCore(
      { id: rec.id, fields: { type: 'discovery', what: 'nope' } },
      { store, rejectTypeChange: true }
    )
    expect(badType.ok).toBe(false)
    if (!badType.ok) expect(badType.code).toBe('type_immutable')

    // Reject empty context {}
    const badCtx = await applyMemoryUpdateCore(
      { id: rec.id, fields: { context: {} } },
      { store }
    )
    expect(badCtx.ok).toBe(false)
    if (!badCtx.ok) {
      expect(badCtx.code).toBe('invalid_fields')
      expect(badCtx.rejectedFields).toEqual(['context'])
    }

    // Valid update
    const updated = await applyMemoryUpdateCore(
      { id: rec.id, fields: { resolution: 'Use --run flag' } },
      { store, clock: { now: () => 5000 } }
    )
    expect(updated.ok).toBe(true)
    if (updated.ok) {
      expect(updated.updatedFields).toEqual(['resolution'])
      expect((updated.record as CommandRecord)?.resolution).toBe('Use --run flag')
    }

    // Deprecate with minReasonLength check
    const shortReason = await deprecateMemoryCore(
      { id: rec.id, reason: 'too short' },
      { store, minReasonLength: 10 }
    )
    expect(shortReason.ok).toBe(false)
    if (!shortReason.ok) expect(shortReason.code).toBe('invalid_reason')

    const dep = await deprecateMemoryCore(
      { id: rec.id, reason: 'verified obsolete by source check' },
      { store, minReasonLength: 10, reasonPrefix: 'manual:mcp: ', clock: { now: () => 6000 } }
    )
    expect(dep.ok).toBe(true)
    expect(map.get(rec.id)?.deprecated).toBe(true)
    expect(map.get(rec.id)?.deprecatedReason).toBe('manual:mcp: verified obsolete by source check')

    // Update rejected while deprecated
    const blocked = await applyMemoryUpdateCore(
      { id: rec.id, fields: { resolution: 'still dead' } },
      { store }
    )
    expect(blocked.ok).toBe(false)
    if (!blocked.ok) expect(blocked.code).toBe('record_deprecated')

    // Restore via patchMany
    const restored = await restoreMemoryCore({ id: rec.id }, { store })
    expect(restored.ok).toBe(true)
    expect(map.get(rec.id)?.deprecated).toBe(false)
    expect(map.get(rec.id)?.deprecatedReason).toBeUndefined()
    expect(patchCalls.some(c => c.patch.deprecated === false && c.patch.deprecatedReason === null)).toBe(true)
  })

  it('normalizes project and context.project via normalizeProject and rejects empty project on scope: project', async () => {
    const normalizeProject = (raw: string) => normalizePortableProject(raw).project
    const cmdRec: CommandRecord = {
      id: '22222222-2222-4222-8222-222222222222',
      type: 'command',
      command: 'pnpm build',
      exitCode: 0,
      outcome: 'success',
      scope: 'project',
      project: 'repo:alpha',
      context: { project: 'repo:alpha', cwd: '/home/me/alpha', intent: 'build' },
      deprecated: false
    }
    const globalRec = makeDiscovery('33333333-3333-4333-8333-333333333333', {
      scope: 'global',
      project: ''
    })
    const { store } = createInMemoryStore([cmdRec, globalRec])

    const fromPath = await applyMemoryUpdateCore(
      { id: cmdRec.id, fields: { project: '/home/me/app' } },
      { store, normalizeProject }
    )
    expect(fromPath.ok).toBe(true)
    if (fromPath.ok) {
      expect(fromPath.updates.project).toBe('repo:app')
      expect(fromPath.record?.project).toBe('repo:app')
    }

    const fromBare = await applyMemoryUpdateCore(
      { id: cmdRec.id, fields: { project: 'app' } },
      { store, normalizeProject }
    )
    expect(fromBare.ok).toBe(true)
    if (fromBare.ok) {
      expect(fromBare.updates.project).toBe('repo:app')
    }

    const fromContextBare = await applyMemoryUpdateCore(
      { id: cmdRec.id, fields: { context: { project: 'app', cwd: '/home/me/app' } } },
      { store, normalizeProject }
    )
    expect(fromContextBare.ok).toBe(true)
    if (fromContextBare.ok) {
      expect((fromContextBare.updates as Partial<CommandRecord>).context).toEqual({
        project: 'repo:app',
        cwd: '/home/me/app'
      })
    }

    // Catch-all project rejected on scope:'project'
    const catchAllRejected = await applyMemoryUpdateCore(
      { id: cmdRec.id, fields: { project: '/home/me' } },
      { store, normalizeProject }
    )
    expect(catchAllRejected.ok).toBe(false)
    if (!catchAllRejected.ok) {
      expect(catchAllRejected.code).toBe('invalid_fields')
      expect(catchAllRejected.rejectedFields).toEqual(['project'])
    }

    // Switching global record to scope:'project' without a project is rejected
    const orphanRejected = await applyMemoryUpdateCore(
      { id: globalRec.id, fields: { scope: 'project' } },
      { store, normalizeProject }
    )
    expect(orphanRejected.ok).toBe(false)
    if (!orphanRejected.ok) {
      expect(orphanRejected.code).toBe('invalid_fields')
      expect(orphanRejected.rejectedFields).toEqual(['scope'])
    }

    // Switching global record to scope:'project' with bare name succeeds and normalizes
    const promoteToProject = await applyMemoryUpdateCore(
      { id: globalRec.id, fields: { scope: 'project', project: 'app' } },
      { store, normalizeProject }
    )
    expect(promoteToProject.ok).toBe(true)
    if (promoteToProject.ok) {
      expect(promoteToProject.updates).toEqual({ scope: 'project', project: 'repo:app' })
      expect(promoteToProject.record?.scope).toBe('project')
      expect(promoteToProject.record?.project).toBe('repo:app')
    }
  })
})

describe('llm-helpers recordLlmUsage and completeWithTool', () => {
  it('completes tool requests with cache control and records token usage', async () => {
    const events: TokenUsageEvent[] = []
    const llm: LlmTransport = {
      complete: async req => {
        expect(req.tools?.[0]?.name).toBe('emit_check')
        expect(req.system).toEqual([
          { text: 'Check system', cacheControl: { type: 'ephemeral' } }
        ])
        return {
          toolUse: { name: 'emit_check', input: { ok: true } },
          usage: { inputTokens: 42, outputTokens: 7, cacheCreationInputTokens: 5, cacheReadInputTokens: 3 }
        }
      }
    }

    const res = await completeWithTool({
      llm,
      model: 'claude-haiku-5-5',
      maxTokens: 200,
      systemPrompt: 'Check system',
      cacheTtl: '5m',
      userPrompt: 'Check input',
      tool: {
        name: 'emit_check',
        description: 'Emit check result',
        input_schema: { type: 'object' }
      },
      tokenUsage: {
        recorder: { record: ev => events.push(ev) },
        clock: { now: () => 12345 },
        source: 'maintenance',
        sessionId: 'sess-1'
      }
    })

    expect(res.toolInput).toEqual({ ok: true })
    expect(events).toEqual([{
      timestamp: 12345,
      source: 'maintenance',
      model: 'claude-haiku-5-5',
      sessionId: 'sess-1',
      inputTokens: 42,
      outputTokens: 7,
      cacheCreationInputTokens: 5,
      cacheReadInputTokens: 3
    }])

    recordLlmUsage({
      recorder: { record: ev => events.push(ev) },
      clock: { now: () => 99999 },
      source: 'rerank',
      model: 'claude-haiku-5-5',
      usage: { inputTokens: 1, outputTokens: 2, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
    })
    expect(events).toHaveLength(2)
  })
})
