import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  CONFLICT_ADJUDICATION_TOOL_NAME,
  CONSOLIDATION_VERIFICATION_TOOL_NAME,
  CURRENTNESS_TOOL_NAME,
  DEFAULT_MAINTENANCE_SETTINGS,
  WARNING_SYNTHESIS_TOOL_NAME,
  aggregateResults,
  emptyTokenUsage,
  hasMaintenanceRunErrors,
  runConflictResolutionCore,
  runConsolidationCore,
  runCrossTypeConsolidationCore,
  runCurrentnessCheckCore,
  runGlobalPromotionCore,
  runWarningSynthesisRunnerCore,
  type CommandRecord,
  type DiscoveryRecord,
  type LlmTransport,
  type MemoryRecord,
  type MemoryStore
} from '../src/index.js'

const NOW = 1_800_000_000_000
const MODEL = 'claude-sonnet-5-6'
const SETTINGS = { ...DEFAULT_MAINTENANCE_SETTINGS, enableConsolidationLlmVerification: true }
const USAGE = { ...emptyTokenUsage(), inputTokens: 10, outputTokens: 2 }
const NEIGHBOR = 'neighbor'
const SEED = 'seed'
const REASON = 'Records remain useful as written.'
const EMBEDDING = [1, 0]
const baseRecord = {
  project: '/workspace/app',
  scope: 'project' as const,
  embedding: EMBEDDING,
  timestamp: NOW - 100
}
const seed: DiscoveryRecord = {
  ...baseRecord,
  id: SEED,
  type: 'discovery',
  what: 'The service refreshes the cache after a settings update.',
  confidence: 'verified',
  usageCount: SETTINGS.globalPromotionMinSuccessCount
}
const neighbor: DiscoveryRecord = { ...seed, id: NEIGHBOR, timestamp: NOW - 200 }
const command: CommandRecord = {
  ...baseRecord,
  id: 'command',
  type: 'command',
  command: 'pnpm check',
  exitCode: 1,
  outcome: 'failure',
  failureCount: SETTINGS.warningSynthesisMinFailures,
  context: { project: baseRecord.project, cwd: baseRecord.project, intent: 'Check the package' }
}
const conflictVerdict = { verdict: 'keep_both', reason: REASON }
const noMerge = { mergeGroups: [], reason: REASON }
const historical = { id: NEIGHBOR, verdict: 'historical_useful', reason: REASON }
const current = { id: SEED, verdict: 'current', reason: REASON }
const promotionRejection = { shouldPromote: false, confidence: 'high', reason: REASON }
const warningFields = { avoid: 'pnpm check', useInstead: 'pnpm test', reason: REASON, severity: 'warning' }

function fixture(records: MemoryRecord[], unchecked = records) {
  const store = {
    query: vi.fn<MemoryStore['query']>().mockResolvedValue(unchecked),
    findSimilarToRecord: vi.fn<MemoryStore['findSimilarToRecord']>(async record =>
      records.filter(match => match.id !== record.id).map(record => ({ record, similarity: 1 }))
    ),
    vectorSearchSimilar: vi.fn<MemoryStore['vectorSearchSimilar']>(async query =>
      query.type === 'warning' ? [] : records
        .filter(record => record.id !== query.excludeId)
        .map(record => ({ record, similarity: 1 }))
    ),
    getById: vi.fn<MemoryStore['getById']>(async id => records.find(record => record.id === id) ?? null),
    patchMany: vi.fn<MemoryStore['patchMany']>(async ids => ids.length),
    update: vi.fn<MemoryStore['update']>().mockResolvedValue(true),
    incrementCounters: vi.fn<MemoryStore['incrementCounters']>().mockResolvedValue(1),
    insert: vi.fn<MemoryStore['insert']>().mockResolvedValue(undefined)
  }
  const verdictCache = {
    loadConsolidationNoMerge: vi.fn(() => null),
    saveConsolidationNoMerge: vi.fn(() => true),
    cleanupConsolidationNoMerge: vi.fn(() => 0),
    loadCurrentnessNoChange: vi.fn(() => false),
    saveCurrentnessNoChange: vi.fn(() => true),
    cleanupCurrentnessNoChange: vi.fn(() => 0)
  }
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
  return {
    store,
    verdictCache,
    llm: { complete: vi.fn<LlmTransport['complete']>() },
    model: MODEL,
    maxTokens: 4096,
    clock: { now: () => NOW },
    embedder: { dimensions: EMBEDDING.length, embed: async () => [EMBEDDING] },
    ids: { nextId: () => 'new-warning' },
    tokenUsage: { record: vi.fn() },
    logger: { info: vi.fn(), warn, error: vi.fn() }
  }
}

afterEach(() => vi.restoreAllMocks())

const runners = [
  {
    operation: 'conflict-resolution', run: runConflictResolutionCore, records: [seed, neighbor],
    unchecked: [seed], tool: CONFLICT_ADJUDICATION_TOOL_NAME, marker: 'lastConflictCheck',
    valid: conflictVerdict, malformed: { verdict: 'keep_both' }, validSummary: { keptBoth: 1 }
  },
  {
    operation: 'consolidation', run: runConsolidationCore, records: [seed, neighbor],
    tool: CONSOLIDATION_VERIFICATION_TOOL_NAME, marker: 'lastConsolidationCheck',
    valid: noMerge, malformed: { mergeGroups: [{}], reason: REASON }, validSummary: { rejected: 1 },
    cache: 'saveConsolidationNoMerge'
  },
  {
    operation: 'cross-type-consolidation', run: runCrossTypeConsolidationCore, records: [seed, command],
    tool: CONSOLIDATION_VERIFICATION_TOOL_NAME, marker: 'lastCrossTypeConsolidationCheck',
    valid: noMerge, malformed: { mergeGroups: [{}], reason: REASON }, validSummary: { rejected: 1 },
    cache: 'saveConsolidationNoMerge'
  },
  {
    operation: 'currentness-check', run: runCurrentnessCheckCore, records: [neighbor, seed],
    tool: CURRENTNESS_TOOL_NAME, marker: 'lastCurrentnessCheck',
    valid: { records: [historical, current], reason: REASON },
    malformed: { records: [historical], reason: REASON }, validSummary: { historical: 1, current: 1 },
    cache: 'saveCurrentnessNoChange'
  },
  {
    operation: 'warning-synthesis', run: runWarningSynthesisRunnerCore, records: [command],
    tool: WARNING_SYNTHESIS_TOOL_NAME, marker: 'lastWarningSynthesisCheck',
    valid: { warning: null }, malformed: { warning: { ...warningFields, severity: 'unknown' } },
    validSummary: { skipped: 1, created: 0 }
  },
  {
    operation: 'global-promotion', run: runGlobalPromotionCore, records: [seed],
    marker: 'lastGlobalCheck', valid: promotionRejection,
    malformed: { shouldPromote: true, reason: REASON }, validSummary: { promoted: 0 }
  }
] as const

describe.each(runners)('$operation completion handling', testCase => {
  it.each([
    ['valid', ''],
    ['refused', 'model refused'],
    ['empty', 'stopReason=end_turn'],
    ['malformed', 'invalid or incomplete'],
    ['truncated', 'stopReason=max_tokens'],
    ['timeout', 'request timed out']
  ])('handles %s completions', async (outcome, diagnostic) => {
    const records = [...testCase.records]
    const unchecked = 'unchecked' in testCase ? [...testCase.unchecked] : records
    const deps = fixture(records, unchecked)
    const output = outcome === 'malformed' ? testCase.malformed : testCase.valid
    const tool = 'tool' in testCase ? testCase.tool : undefined
    const content = tool ? { toolUse: { name: tool, input: output } } : { text: JSON.stringify(output) }
    const validStop = tool ? 'tool_use' : 'end_turn'
    if (outcome === 'timeout') {
      deps.llm.complete.mockRejectedValue(new Error(diagnostic))
    } else {
      const stopReason = outcome === 'refused' ? 'refusal' : outcome === 'truncated' ? 'max_tokens'
        : outcome === 'empty' ? 'end_turn' : validStop
      deps.llm.complete.mockResolvedValue({
        ...(outcome === 'empty' ? { text: '' } : content),
        stopReason,
        usage: USAGE
      })
    }

    const result = await testCase.run(false, SETTINGS, deps)
    const refused = outcome === 'refused'
    const valid = outcome === 'valid'
    const failed = !valid && !refused
    expect(deps.llm.complete).toHaveBeenCalledTimes(1)
    expect(deps.tokenUsage.record).toHaveBeenCalledTimes(outcome === 'timeout' ? 0 : 1)
    expect(result.summary).toMatchObject({ refused: Number(refused), errors: Number(failed) })
    const results = [{ ...result, operation: testCase.operation, duration: 0, dryRun: false }]
    expect(hasMaintenanceRunErrors(results, aggregateResults(results))).toBe(failed)

    if (valid) expect(result.summary).toMatchObject(testCase.validSummary)
    if (!valid) expect(result.actions).toEqual([])
    if (diagnostic) expect(deps.logger.warn).toHaveBeenCalledWith(expect.stringContaining(diagnostic))
    if (refused) {
      const warning = deps.logger.warn.mock.calls[0][0]
      for (const value of [testCase.operation, MODEL, ...records.map(record => record.id)]) {
        expect(warning).toContain(value)
      }
    }
    if (testCase.operation === 'currentness-check' && !valid) {
      expect(result.summary).toMatchObject({ historical: 0, current: 0, deprecated: 0 })
    }
    if (testCase.operation === 'global-promotion') expect(result.summary.checked).toBe(Number(valid))
    if ('cache' in testCase) expect(deps.verdictCache[testCase.cache]).toHaveBeenCalledTimes(Number(valid))
    expect(deps.store.insert).not.toHaveBeenCalled()
    if (failed) {
      expect(deps.store.patchMany).not.toHaveBeenCalled()
    } else {
      expect(deps.store.patchMany).toHaveBeenCalledTimes(1)
      const [[ids, patch]] = deps.store.patchMany.mock.calls
      expect([...ids].sort()).toEqual(unchecked.map(record => record.id).sort())
      expect(patch).toEqual({ [testCase.marker]: NOW })
    }
  })
})

const mergeGroup = { keptId: SEED, mergedIds: [NEIGHBOR] }
it.each([
  ['legacy keeper-only verdict', { shouldMerge: true, keptId: SEED, reason: REASON }],
  ['missing group reason', { mergeGroups: [mergeGroup], reason: REASON }],
  ['blank group reason', { mergeGroups: [{ ...mergeGroup, reason: '  ' }], reason: REASON }]
])('rejects consolidation with a %s', async (_label, input) => {
  const deps = fixture([seed, neighbor])
  deps.llm.complete.mockResolvedValue({
    toolUse: { name: CONSOLIDATION_VERIFICATION_TOOL_NAME, input },
    stopReason: 'tool_use',
    usage: USAGE
  })

  const result = await runConsolidationCore(false, SETTINGS, deps)
  expect(result.summary).toMatchObject({ errors: 1, deprecated: 0 })
  expect(result.actions).toEqual([])
  expect(deps.store.patchMany).not.toHaveBeenCalled()
  expect(deps.verdictCache.saveConsolidationNoMerge).not.toHaveBeenCalled()
})

it('keeps the explicit cross-type fallback merge when LLM verification is disabled', async () => {
  const deps = fixture([seed, command])

  const result = await runCrossTypeConsolidationCore(false, {
    ...SETTINGS, enableConsolidationLlmVerification: false
  }, deps)
  expect(result.summary).toMatchObject({ errors: 0, merged: 1, deprecated: 1 })
  expect(result.actions).toMatchObject([{ type: 'merge', recordId: SEED, details: { deprecatedIds: [command.id] } }])
  expect(deps.llm.complete).not.toHaveBeenCalled()
})

const supersededNeighbor = { ...historical, verdict: 'superseded', supersedingRecordId: SEED }
it.each([
  ['missing cluster reason', { records: [historical, current] }],
  ['mutual cycle', {
    records: [supersededNeighbor, { ...current, verdict: 'superseded', supersedingRecordId: NEIGHBOR }],
    reason: REASON
  }],
  ['unresolved replacement', {
    records: [{ ...supersededNeighbor, supersedingRecordId: 'outside-cluster' }, current],
    reason: REASON
  }]
])('rejects currentness with a %s', async (_label, input) => {
  const deps = fixture([neighbor, seed])
  deps.llm.complete.mockResolvedValue({
    toolUse: { name: CURRENTNESS_TOOL_NAME, input },
    stopReason: 'tool_use',
    usage: USAGE
  })

  const result = await runCurrentnessCheckCore(false, SETTINGS, deps)
  expect(result.summary).toMatchObject({ errors: 1, historical: 0, current: 0, deprecated: 0 })
  expect(deps.store.patchMany).not.toHaveBeenCalled()
  expect(deps.verdictCache.saveCurrentnessNoChange).not.toHaveBeenCalled()
})

it('counts currentness cache hits without counting historical verdicts', async () => {
  const deps = fixture([neighbor, seed])
  deps.verdictCache.loadCurrentnessNoChange.mockReturnValue(true)

  const result = await runCurrentnessCheckCore(false, SETTINGS, deps)
  expect(result.summary).toMatchObject({ errors: 0, cachedHits: 1, historical: 0 })
  expect(deps.llm.complete).not.toHaveBeenCalled()
  expect(deps.store.patchMany).toHaveBeenCalledWith([NEIGHBOR, SEED], { lastCurrentnessCheck: NOW })
})

const promotionJson = JSON.stringify({ ...promotionRejection, shouldPromote: true })
const codeFence = '```'
const fencedPromotion = `${codeFence}json\n${promotionJson}\n${codeFence}`
it.each([
  ['plain JSON', `  ${promotionJson}\n`, true],
  ['fenced JSON', fencedPromotion, true],
  ['contradictory objects', `${promotionJson}\n${JSON.stringify(promotionRejection)}`, false],
  ['array', `[${promotionJson}]`, false],
  ['surrounding prose', `My decision is ${promotionJson}.`, false],
  ['multiple fences', `${fencedPromotion}\n${fencedPromotion}`, false]
] as const)('handles global promotion output with %s', async (_label, text, valid) => {
  const deps = fixture([seed])
  deps.llm.complete.mockResolvedValue({ text, stopReason: 'end_turn', usage: USAGE })

  const result = await runGlobalPromotionCore(false, SETTINGS, deps)
  expect(result.summary).toMatchObject({ checked: Number(valid), promoted: Number(valid), errors: Number(!valid) })
  if (valid) {
    expect(deps.store.patchMany).toHaveBeenCalledWith([SEED], { scope: 'global' })
  } else {
    expect(deps.store.patchMany).not.toHaveBeenCalled()
  }
})

it.each([false, true])('continues past a refused conflict pair and rolls back pending actions on error=%s', async laterError => {
  const mergeable = { ...neighbor, id: 'mergeable' }
  const extra = { ...neighbor, id: 'other' }
  const records = laterError ? [seed, neighbor, mergeable, extra] : [seed, neighbor, mergeable]
  const deps = fixture(records, [seed])
  deps.llm.complete
    .mockResolvedValueOnce({ stopReason: 'refusal', usage: USAGE })
    .mockResolvedValueOnce({
      stopReason: 'tool_use',
      toolUse: { name: CONFLICT_ADJUDICATION_TOOL_NAME, input: { ...conflictVerdict, verdict: 'deprecate_existing' } },
      usage: USAGE
    })
    .mockResolvedValueOnce({ stopReason: 'end_turn', usage: USAGE })

  const result = await runConflictResolutionCore(false, SETTINGS, deps)
  expect(result.summary).toMatchObject({ refused: 1, checked: 1, errors: Number(laterError) })
  expect(deps.llm.complete).toHaveBeenCalledTimes(laterError ? 3 : 2)
  if (laterError) {
    expect(result.actions).toEqual([])
    expect(deps.store.patchMany).not.toHaveBeenCalled()
  } else {
    expect(result.actions).toMatchObject([{ type: 'deprecate', recordId: mergeable.id }])
    expect(deps.store.patchMany).toHaveBeenCalledWith([SEED], { lastConflictCheck: NOW })
  }
})

it('keeps warning synthesis retryable after an insert failure', async () => {
  const deps = fixture([command])
  deps.llm.complete.mockResolvedValue({
    toolUse: { name: WARNING_SYNTHESIS_TOOL_NAME, input: { warning: warningFields } },
    stopReason: 'tool_use',
    usage: USAGE
  })
  deps.store.insert.mockRejectedValueOnce(new Error('disk write failed'))

  const result = await runWarningSynthesisRunnerCore(false, SETTINGS, deps)
  expect(result.summary).toMatchObject({ errors: 1, refused: 0, created: 0 })
  expect(deps.logger.warn).toHaveBeenCalledWith(expect.stringContaining('disk write failed'))
  expect(deps.store.patchMany).not.toHaveBeenCalled()
})
