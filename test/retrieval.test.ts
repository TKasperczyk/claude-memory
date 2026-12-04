import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@claude-memory/core'
import { DEFAULT_CONFIG, type HybridSearchResult, type InjectionSessionRecord, type RetrievalSettings } from '../src/lib/types.js'
import { extractFallbackKeywords, retrieveContext } from '../src/lib/retrieval.js'
import { createMockCommandRecord } from './helpers.js'
import { loadSettings } from '../src/lib/settings.js'
import { closeLanceDB, fetchRecordsByIds, hybridSearch, initLanceDB } from '../src/lib/lancedb.js'
import { embed, embedBatch } from '../src/lib/embed.js'
import { createAnthropicClient } from '../src/lib/anthropic.js'
import {
  appendRecentlyInjectedIds,
  loadSessionTracking,
  updateSessionPromptStateIfVersion,
  updateSessionRetrievalState
} from '../src/lib/session-tracking.js'

vi.mock('../src/lib/lancedb.js', async () => {
  const actual = await vi.importActual<typeof import('../src/lib/lancedb.js')>('../src/lib/lancedb.js')
  return {
    initLanceDB: vi.fn(),
    closeLanceDB: vi.fn(),
    hybridSearch: vi.fn(),
    fetchRecordsByIds: vi.fn(),
    computeUsageRatio: actual.computeUsageRatio
  }
})

vi.mock('../src/lib/embed.js', () => ({
  embed: vi.fn(),
  embedBatch: vi.fn()
}))

vi.mock('../src/lib/anthropic.js', () => ({
  CLAUDE_CODE_SYSTEM_PROMPT: 'Claude Code system prompt',
  createAnthropicClient: vi.fn()
}))

vi.mock('../src/lib/token-usage-events.js', () => ({
  recordTokenUsageEventsAsync: vi.fn()
}))

vi.mock('../src/lib/settings.js', () => ({
  loadSettings: vi.fn()
}))

vi.mock('../src/lib/session-tracking.js', async () => {
  const actual = await vi.importActual<typeof import('../src/lib/session-tracking.js')>('../src/lib/session-tracking.js')
  return {
    ...actual,
    loadSessionTracking: vi.fn(),
    updateSessionPromptStateIfVersion: vi.fn(),
    updateSessionRetrievalState: vi.fn()
  }
})

const BASE_SETTINGS: RetrievalSettings = {
  ...DEFAULT_SETTINGS,
  minSemanticSimilarity: 0.65,
  minScore: 0.45,
  minSemanticOnlyScore: 0.65,
  maxRecords: 5,
  maxTokens: 2000,
  mmrLambda: 0.7,
  usageRatioWeight: 0.2,
  keywordBonus: 0.08,
  projectMatchBonus: 0.05,
  enableTopicSuppression: true,
  topicChangeThreshold: 0.3,
  recentlyInjectedWindow: 20,
  suppressionMode: 'soft',
  suppressionPenalty: 0.5,
  stage1MinSimilarity: 0.45,
  rerankCandidateLimit: 18,
  rerankMaxRecords: 5,
  rerankTimeoutMs: 4000,
  maxKeywordQueries: 4,
  maxKeywordErrors: 2,
  maxKeywordCommands: 2,
  prePromptTimeoutMs: 5000,
  maxSemanticQueryChars: 1200
}

const PROJECT_ROOT = process.cwd()

const mockedLoadSettings = vi.mocked(loadSettings)
const mockedHybridSearch = vi.mocked(hybridSearch)
const mockedFetchRecordsByIds = vi.mocked(fetchRecordsByIds)
const mockedEmbed = vi.mocked(embed)
const mockedEmbedBatch = vi.mocked(embedBatch)
const mockedCreateAnthropicClient = vi.mocked(createAnthropicClient)
const mockedInitLanceDB = vi.mocked(initLanceDB)
const mockedCloseLanceDB = vi.mocked(closeLanceDB)
const mockedLoadSessionTracking = vi.mocked(loadSessionTracking)
const mockedUpdateSessionPromptStateIfVersion = vi.mocked(updateSessionPromptStateIfVersion)
const mockedUpdateSessionRetrievalState = vi.mocked(updateSessionRetrievalState)

const makeSettings = (overrides: Partial<RetrievalSettings> = {}): RetrievalSettings => ({
  ...BASE_SETTINGS,
  ...overrides
})

const makeResult = (
  id: string,
  embedding: number[],
  score: number,
  similarity: number = score,
  keywordMatch: boolean = true
): HybridSearchResult => ({
  record: createMockCommandRecord({
    id,
    command: `command-${id}`,
    embedding
  }),
  score,
  similarity,
  keywordMatch
})

const makeSession = (overrides: Partial<InjectionSessionRecord> = {}): InjectionSessionRecord => ({
  sessionId: 'session-1',
  createdAt: Date.now(),
  lastActivity: Date.now(),
  memories: [],
  recentlyInjectedIds: [],
  previousPromptEmbedding: null,
  retrievalStateVersion: 0,
  ...overrides
})

beforeEach(() => {
  vi.clearAllMocks()
  mockedLoadSettings.mockReturnValue(makeSettings())
  mockedEmbed.mockResolvedValue([0.95, 0.05])
  mockedEmbedBatch.mockImplementation((texts, cfg, opts) =>
    Promise.all(texts.map(text => mockedEmbed(text, cfg, opts)))
  )
  mockedCreateAnthropicClient.mockResolvedValue(null)
  mockedHybridSearch.mockResolvedValue([])
  mockedFetchRecordsByIds.mockResolvedValue([])
  mockedInitLanceDB.mockResolvedValue(undefined)
  mockedCloseLanceDB.mockResolvedValue(undefined)
  mockedLoadSessionTracking.mockReturnValue(null)
  mockedUpdateSessionPromptStateIfVersion.mockReturnValue(makeSession({ retrievalStateVersion: 1 }))
  mockedUpdateSessionRetrievalState.mockReturnValue(null)
})

afterEach(() => {
  vi.useRealTimers()
})

describe('Fallback keyword extraction', () => {
  it('extracts discrete conservative needles from natural-language meta questions', () => {
    const prompt = 'Does the skill tell you how our miconet network is set up, e.g. the two mikrotiks (arda and arda2), where the firewall is'

    const keywords = extractFallbackKeywords(prompt, DEFAULT_SETTINGS.maxKeywordQueries)

    expect(keywords).toEqual(['miconet', 'network', 'mikrotiks', 'arda', 'arda2', 'firewall'])
    expect(keywords).not.toContain(prompt)
  })

  it('drops single-letter titlecase and acronym tokens', () => {
    expect(extractFallbackKeywords('C R X', 10)).toEqual([])
  })

  it('keeps allowlisted short technical tokens', () => {
    expect(extractFallbackKeywords('ssh dns sql api tcp udp jq ip k8s', 20)).toEqual([
      'ssh',
      'dns',
      'sql',
      'api',
      'tcp',
      'udp',
      'jq',
      'ip',
      'k8s'
    ])
  })

  it('keeps unicode lowercase tokens intact', () => {
    expect(extractFallbackKeywords('café error', 10)).toEqual(['café'])
  })

  it('does not emit broad whole-prompt needles for filler prompts', () => {
    expect(extractFallbackKeywords('ok continue', 10)).toEqual([])
    expect(extractFallbackKeywords('whats the status of things', 10)).toEqual([])
  })
})

describe('Topic suppression', () => {
  it('filters suppressed IDs in hard mode and reports diagnostics', async () => {
    mockedLoadSessionTracking.mockReturnValue(makeSession({
      sessionId: 'session-hard',
      recentlyInjectedIds: ['suppressed'],
      previousPromptEmbedding: [0.95, 0.05]
    }))
    const suppressed = makeResult('suppressed', [0.95, 0.05], 0.9, 0.9, false)
    const fresh = makeResult('fresh', [0.9, 0.1], 0.8, 0.8, false)
    mockedHybridSearch.mockImplementation(async params => params.vectorWeight === 1 ? [suppressed, fresh] : [])

    const result = await retrieveContext(
      { prompt: 'same topic', cwd: PROJECT_ROOT, sessionId: 'session-hard' },
      DEFAULT_CONFIG,
      {
        projectRoot: PROJECT_ROOT,
        diagnostic: true,
        settingsOverride: { suppressionMode: 'hard', minScore: 0.05 }
      }
    )

    expect(result.results.map(item => item.record.id)).toEqual(['fresh'])
    const suppressedNearMiss = result.diagnostics?.search.nearMisses.find(entry => entry.record.record.id === 'suppressed')
    expect(suppressedNearMiss?.record.suppression).toEqual({
      suppressed: true,
      mode: 'hard',
      originalScore: expect.any(Number)
    })
    expect(suppressedNearMiss?.exclusionReasons[0].reason).toBe('recently_injected_suppression')
    expect(mockedUpdateSessionPromptStateIfVersion.mock.calls.at(-1)?.[1]).toMatchObject({
      previousPromptEmbedding: [0.95, 0.05]
    })
    expect(mockedUpdateSessionRetrievalState).not.toHaveBeenCalled()
  })

  it('downweights suppressed IDs in soft mode', async () => {
    mockedLoadSessionTracking.mockReturnValue(makeSession({
      sessionId: 'session-soft',
      recentlyInjectedIds: ['suppressed'],
      previousPromptEmbedding: [0.95, 0.05]
    }))
    const suppressed = makeResult('suppressed', [0.95, 0.05], 0.9, 0.9, false)
    const fresh = makeResult('fresh', [0.9, 0.1], 0.8, 0.8, false)
    mockedHybridSearch.mockImplementation(async params => params.vectorWeight === 1 ? [suppressed, fresh] : [])

    const result = await retrieveContext(
      { prompt: 'same topic', cwd: PROJECT_ROOT, sessionId: 'session-soft' },
      DEFAULT_CONFIG,
      {
        projectRoot: PROJECT_ROOT,
        settingsOverride: { suppressionMode: 'soft', suppressionPenalty: 0.5, minScore: 0.05 }
      }
    )

    const suppressedResult = result.results.find(item => item.record.id === 'suppressed')
    expect(suppressedResult?.suppression).toEqual({
      suppressed: true,
      mode: 'soft',
      originalScore: expect.any(Number)
    })
    expect(suppressedResult?.score).toBeCloseTo(suppressedResult!.suppression!.originalScore * 0.5)
  })

  it('clears suppression on topic shift and lets suppressed IDs through', async () => {
    mockedEmbed.mockResolvedValue([1, 0])
    mockedUpdateSessionRetrievalState.mockReturnValueOnce(makeSession({ retrievalStateVersion: 1 }))
    mockedLoadSessionTracking.mockReturnValue(makeSession({
      sessionId: 'session-shift',
      recentlyInjectedIds: ['suppressed'],
      previousPromptEmbedding: [0, 1]
    }))
    const suppressed = makeResult('suppressed', [1, 0], 0.9, 0.9, false)
    mockedHybridSearch.mockImplementation(async params => params.vectorWeight === 1 ? [suppressed] : [])

    const result = await retrieveContext(
      { prompt: 'new topic', cwd: PROJECT_ROOT, sessionId: 'session-shift' },
      DEFAULT_CONFIG,
      {
        projectRoot: PROJECT_ROOT,
        settingsOverride: { suppressionMode: 'hard', topicChangeThreshold: 0.3, minScore: 0.05 }
      }
    )

    expect(result.results.map(item => item.record.id)).toEqual(['suppressed'])
    expect(mockedUpdateSessionRetrievalState.mock.calls[0][1]).toMatchObject({
      recentlyInjectedIds: []
    })
    expect(mockedUpdateSessionPromptStateIfVersion.mock.calls[0][1].expectedRetrievalStateVersion).toBe(1)
  })

  it('does not suppress on first prompt without a previous embedding', async () => {
    mockedLoadSessionTracking.mockReturnValue(makeSession({
      sessionId: 'session-first',
      recentlyInjectedIds: ['suppressed'],
      previousPromptEmbedding: null
    }))
    const suppressed = makeResult('suppressed', [0.95, 0.05], 0.9, 0.9, false)
    mockedHybridSearch.mockImplementation(async params => params.vectorWeight === 1 ? [suppressed] : [])

    const result = await retrieveContext(
      { prompt: 'first prompt', cwd: PROJECT_ROOT, sessionId: 'session-first' },
      DEFAULT_CONFIG,
      {
        projectRoot: PROJECT_ROOT,
        settingsOverride: { suppressionMode: 'hard', minScore: 0.05 }
      }
    )

    expect(result.results.map(item => item.record.id)).toEqual(['suppressed'])
    expect(mockedUpdateSessionPromptStateIfVersion).toHaveBeenCalledTimes(1)
    expect(mockedUpdateSessionPromptStateIfVersion.mock.calls[0][1]).toMatchObject({
      previousPromptEmbedding: [0.95, 0.05]
    })
    expect(mockedUpdateSessionRetrievalState).not.toHaveBeenCalled()
  })

  it('slides the recently injected ID window', () => {
    const existing = Array.from({ length: 20 }, (_, index) => `id-${index + 1}`)

    const next = appendRecentlyInjectedIds(existing, ['id-21'], 20)

    expect(next).toHaveLength(20)
    expect(next[0]).toBe('id-2')
    expect(next.at(-1)).toBe('id-21')
  })

  it('skips suppression writeback when requested by diagnostic callers', async () => {
    mockedEmbed.mockResolvedValue([1, 0])
    mockedLoadSessionTracking.mockReturnValue(makeSession({
      sessionId: 'session-preview',
      recentlyInjectedIds: ['suppressed'],
      previousPromptEmbedding: [0, 1]
    }))
    const fresh = makeResult('fresh', [0.95, 0.05], 0.9, 0.9, false)
    mockedHybridSearch.mockImplementation(async params => params.vectorWeight === 1 ? [fresh] : [])

    await retrieveContext(
      { prompt: 'dashboard preview', cwd: PROJECT_ROOT, sessionId: 'session-preview', skipSuppressionWriteback: true },
      DEFAULT_CONFIG,
      {
        projectRoot: PROJECT_ROOT,
        diagnostic: true,
        settingsOverride: { minScore: 0.05 }
      }
    )

    expect(mockedUpdateSessionRetrievalState).not.toHaveBeenCalled()
    expect(mockedUpdateSessionPromptStateIfVersion).not.toHaveBeenCalled()
  })
})

describe('MMR re-ranking', () => {
  it('diversifies results with low lambda', async () => {
    mockedEmbed.mockResolvedValue([1, 0])
    const candidates = [
      makeResult('a', [1, 0], 0.9),
      makeResult('b', [0.99, 0.01], 0.85),
      makeResult('c', [0, 1], 0.8)
    ]

    mockedHybridSearch.mockImplementation(async params => {
      if (params.vectorWeight === 0) return candidates
      return []
    })

    const result = await retrieveContext(
      { prompt: 'find relevant memories', cwd: PROJECT_ROOT },
      DEFAULT_CONFIG,
      { projectRoot: PROJECT_ROOT, settingsOverride: { maxRecords: 2, rerankMaxRecords: 2, mmrLambda: 0.2, minScore: 0.05 } }
    )

    expect(result.results.map(item => item.record.id)).toEqual(['a', 'c'])
  })

  it('follows relevance when lambda is high', async () => {
    mockedEmbed.mockResolvedValue([1, 0])
    const candidates = [
      makeResult('a', [1, 0], 0.9),
      makeResult('b', [0.99, 0.01], 0.85),
      makeResult('c', [0, 1], 0.8)
    ]

    mockedHybridSearch.mockImplementation(async params => {
      if (params.vectorWeight === 0) return candidates
      return []
    })

    const result = await retrieveContext(
      { prompt: 'find relevant memories', cwd: PROJECT_ROOT },
      DEFAULT_CONFIG,
      { projectRoot: PROJECT_ROOT, settingsOverride: { maxRecords: 2, rerankMaxRecords: 2, mmrLambda: 1, minScore: 0.05 } }
    )

    expect(result.results.map(item => item.record.id)).toEqual(['a', 'b'])
  })

  it('handles empty and single result sets', async () => {
    mockedHybridSearch.mockImplementation(async () => [])

    const empty = await retrieveContext(
      { prompt: 'no hits', cwd: PROJECT_ROOT },
      DEFAULT_CONFIG,
      { projectRoot: PROJECT_ROOT }
    )

    expect(empty.results).toEqual([])
    expect(empty.context).toBeNull()

    const single = makeResult('solo', [1, 0], 0.75)
    mockedHybridSearch.mockImplementation(async params => {
      if (params.vectorWeight === 0) return [single]
      return []
    })

    const one = await retrieveContext(
      { prompt: 'single hit', cwd: PROJECT_ROOT },
      DEFAULT_CONFIG,
      { projectRoot: PROJECT_ROOT }
    )

    expect(one.results).toHaveLength(1)
    expect(one.results[0].record.id).toBe('solo')
  })
})

describe('Diagnostics and near misses', () => {
  it('returns near-miss details in diagnostic mode', async () => {
    mockedEmbed.mockResolvedValue([1, 0])
    const qualified = [makeResult('primary', [1, 0], 0.9, 0.9, false)]
    const lowShared = makeResult('near', [0.3, Math.sqrt(1 - 0.09)], 0.3, 0.3, false)
    lowShared.record.scope = 'environment'
    lowShared.record.project = ''

    mockedHybridSearch.mockImplementation(async params => {
      if (params.vectorWeight === 1) return [...qualified, lowShared]
      return []
    })

    const result = await retrieveContext(
      { prompt: 'diagnostic search', cwd: PROJECT_ROOT },
      DEFAULT_CONFIG,
      { projectRoot: PROJECT_ROOT, diagnostic: true }
    )

    expect(result.diagnostics?.search.nearMisses).toHaveLength(1)
    expect(result.diagnostics?.search.nearMisses[0].record.record.id).toBe('near')
  })

  it('omits diagnostics in normal mode', async () => {
    const qualified = [makeResult('primary', [1, 0], 0.9)]

    mockedHybridSearch.mockResolvedValue(qualified)

    const result = await retrieveContext(
      { prompt: 'normal search', cwd: PROJECT_ROOT },
      DEFAULT_CONFIG,
      { projectRoot: PROJECT_ROOT }
    )

    expect(result.diagnostics).toBeUndefined()
  })
})

describe('Timeout handling', () => {
  it('returns timedOut when retrieval exceeds the configured timeout', async () => {
    vi.useFakeTimers()
    mockedLoadSettings.mockReturnValue(makeSettings({ prePromptTimeoutMs: 5 }))
    mockedInitLanceDB.mockImplementation(() => new Promise(() => {}))

    const pending = retrieveContext(
      { prompt: 'long running retrieval', cwd: PROJECT_ROOT },
      DEFAULT_CONFIG,
      { projectRoot: PROJECT_ROOT }
    )

    await vi.advanceTimersByTimeAsync(10)
    const result = await pending

    expect(result.timedOut).toBe(true)
    expect(result.context).toBeNull()
    expect(result.results).toEqual([])
  })
})

describe('Unified scoring', () => {
  it('re-scores keyword-only matches using cosine similarity', async () => {
    const kwRelevant = makeResult('kw-relevant', [0.95, 0.05], 1.0, 0)
    const kwIrrelevant = makeResult('kw-irrelevant', [0, 1], 1.0, 0)
    const semantic = makeResult('semantic', [0.7, 0.3], 0.7, 0.7, false)

    mockedHybridSearch.mockImplementation(async params => {
      if (params.vectorWeight === 0) return [kwRelevant, kwIrrelevant]
      return [semantic]
    })

    const result = await retrieveContext(
      { prompt: 'test unified scoring', cwd: PROJECT_ROOT },
      DEFAULT_CONFIG,
      { projectRoot: PROJECT_ROOT, settingsOverride: { minScore: 0.05 } }
    )

    expect(result.results[0].record.id).toBe('kw-relevant')
    expect(result.results[0].score).toBeLessThan(1.0)
    expect(result.results[0].score).toBeGreaterThan(0.5)
    const ids = result.results.map(r => r.record.id)
    const irrelevantIdx = ids.indexOf('kw-irrelevant')
    const relevantIdx = ids.indexOf('kw-relevant')
    expect(irrelevantIdx === -1 || irrelevantIdx > relevantIdx).toBe(true)
  })

  it('filters out keyword matches with low semantic relevance', async () => {
    const kwJunk = makeResult('junk', [0, 1], 1.0, 0)

    mockedHybridSearch.mockImplementation(async params => {
      if (params.vectorWeight === 0) return [kwJunk]
      return []
    })

    const result = await retrieveContext(
      { prompt: 'test filtering', cwd: PROJECT_ROOT },
      DEFAULT_CONFIG,
      { projectRoot: PROJECT_ROOT }
    )

    expect(result.results).toHaveLength(0)
  })

  it('boosts project-matching memories over non-matching ones', async () => {
    const projectMatch = makeResult('project-match', [0.8, 0.2], 0.7, 0.7, false)
    projectMatch.record.project = PROJECT_ROOT
    const nonMatch = makeResult('non-match', [0.8, 0.2], 0.7, 0.7, false)
    nonMatch.record.project = '/some/other/project'

    mockedHybridSearch.mockImplementation(async params => {
      if (params.vectorWeight === 0) return []
      return [nonMatch, projectMatch]
    })

    const result = await retrieveContext(
      { prompt: 'test project boost', cwd: PROJECT_ROOT },
      DEFAULT_CONFIG,
      { projectRoot: PROJECT_ROOT, settingsOverride: { minScore: 0.05 } }
    )

    expect(result.results.length).toBe(2)
    expect(result.results[0].record.id).toBe('project-match')
    expect(result.results[0].score).toBeGreaterThan(result.results[1].score)
  })

  it('fails closed on embedding outage without injecting broad-BM25 matches', async () => {
    mockedEmbed.mockRejectedValue(new Error('Embedding service down'))

    const kwResult = makeResult('kw', [1, 0], 1.0, 0)

    mockedHybridSearch.mockImplementation(async params => {
      if (params.vectorWeight === 0) return [kwResult]
      return []
    })

    const failClosed = await retrieveContext(
      { prompt: 'keyword only fallback', cwd: PROJECT_ROOT },
      DEFAULT_CONFIG,
      { projectRoot: PROJECT_ROOT }
    )
    expect(failClosed.results).toHaveLength(0)
    expect(failClosed.telemetry?.abstainReason).toBe('embedding_unavailable')
  })
})
