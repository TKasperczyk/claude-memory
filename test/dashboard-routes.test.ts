import { afterAll, beforeEach, describe, expect, it, vi } from 'vitest'
import express from 'express'
import request from 'supertest'
import nodeFs from 'fs'
import fs from 'fs/promises'
import os from 'os'
import path from 'path'

const testStorageRoot = await vi.hoisted(async () => {
  const [fsMod, osMod, pathMod] = await Promise.all([import('fs'), import('os'), import('path')])
  return fsMod.mkdtempSync(pathMod.join(osMod.tmpdir(), 'claude-memory-dashboard-routes-test-'))
})

vi.mock('../src/lib/paths.js', async () => {
  const actual = await vi.importActual<typeof import('../src/lib/paths.js')>('../src/lib/paths.js')
  return {
    ...actual,
    CLAUDE_MEMORY_ROOT: testStorageRoot,
    DEBUG_LOG_FILE: path.join(testStorageRoot, 'debug.log'),
    LOCKS_DIR: path.join(testStorageRoot, 'locks'),
    SELF_UPDATE_STATE_PATH: path.join(testStorageRoot, 'self-update-state.json'),
    SELF_UPDATE_LOCK_PATH: path.join(testStorageRoot, 'locks', 'self-update.lock')
  }
})
import { DEFAULT_CONFIG, EMBEDDING_DIM } from '../src/lib/types.js'
import { embed } from '../src/lib/embed.js'
import { searchRankedCandidates } from '../src/lib/ranked-search.js'
import { createExtractionsRouter } from '../dashboard/server/routes/extractions.js'
import { createInstallationRouter } from '../dashboard/server/routes/installation.js'
import { createMaintenanceRouter } from '../dashboard/server/routes/maintenance.js'
import { createMemoryRouter } from '../dashboard/server/routes/memory.js'
import { createPreviewRouter } from '../dashboard/server/routes/preview.js'
import { createSessionsRouter } from '../dashboard/server/routes/sessions.js'
import { createSettingsRouter } from '../dashboard/server/routes/settings.js'
import {
  coerceRetrievalSettings,
  getDefaultMaintenanceSettings,
  getDefaultSettings,
  loadSettings,
  resetSettings,
  saveSettings,
  validateSettingValue
} from '../src/lib/settings.js'
import {
  ClaudeSettingsError,
  getHookStatus,
  getInstallationStatus,
  installAll,
  installHooks,
  uninstallAll,
  uninstallHooks
} from '../src/lib/installer.js'
import {
  buildKeywordFilter,
  countRecords,
  deleteRecord,
  deleteRecordsByIds,
  escapeFilterValue,
  fetchRecordsByIds,
  getRecord,
  getRecordStats,
  hybridSearch,
  insertRecord,
  iterateRecords,
  patchRecordsByIds,
  queryRecords,
  resetCollection,
  updateRecord
} from '../src/lib/lancedb.js'
import { markDeprecated } from '../src/lib/maintenance/operations.js'
import { ensureClient } from '../src/lib/lancedb-client.js'
import { mergeNearMisses } from '@claude-memory/core'
import { retrieveContext } from '../src/lib/retrieval.js'
import { getTokenUsageActivity } from '../src/lib/token-usage-events.js'
import { reviewInjection, reviewInjectionStreaming } from '../src/lib/injection-review.js'
import { deleteExtractionRun, getExtractionRun, listExtractionRuns, listInProgressExtractions } from '../src/lib/extraction-log.js'
import { reviewExtraction, reviewExtractionStreaming } from '../src/lib/extraction-review.js'
import {
  deleteReview,
  getInjectionReview,
  hasInjectionReview,
  getMaintenanceReview,
  getReview,
  saveMaintenanceReview,
  saveReview
} from '../src/lib/review-storage.js'
import { dedupeInjectedMemories, listAllSessions, loadSessionTracking } from '../src/lib/session-tracking.js'
import { reviewMaintenanceResult, reviewMaintenanceResultStreaming } from '../src/lib/maintenance-review.js'
import {
  runAllMaintenance,
  runMaintenanceOperation
} from '../src/lib/maintenance-api.js'
import { executeChatTool } from '../dashboard/server/lib/chat-tools.js'
import type { ExtractionRun } from '@claude-memory/core'

vi.mock('../src/lib/settings.js', () => ({
  getDefaultMaintenanceSettings: vi.fn(),
  getDefaultSettings: vi.fn(),
  loadSettings: vi.fn(),
  resetSettings: vi.fn(),
  saveSettings: vi.fn(),
  validateSettingValue: vi.fn(),
  coerceRetrievalSettings: vi.fn()
}))

vi.mock('../src/lib/embed.js', () => ({
  embed: vi.fn()
}))

vi.mock('../src/lib/ranked-search.js', () => ({
  searchRankedCandidates: vi.fn()
}))

vi.mock('../src/lib/installer.js', () => {
  class ClaudeSettingsError extends Error {
    constructor(message: string) {
      super(message)
      this.name = 'ClaudeSettingsError'
    }
  }

  return {
    ClaudeSettingsError,
    getHookStatus: vi.fn(),
    getInstallationStatus: vi.fn(),
    installAll: vi.fn(),
    installHooks: vi.fn(),
    uninstallAll: vi.fn(),
    uninstallHooks: vi.fn()
  }
})

vi.mock('../src/lib/lancedb.js', () => ({
  insertRecord: vi.fn(),
  countRecords: vi.fn(),
  deleteRecord: vi.fn(),
  deleteRecordsByIds: vi.fn(),
  escapeFilterValue: vi.fn(),
  fetchRecordsByIds: vi.fn(),
  getRecord: vi.fn(),
  getRecordStats: vi.fn(),
  hybridSearch: vi.fn(),
  iterateRecords: vi.fn(),
  patchRecordsByIds: vi.fn(),
  queryRecords: vi.fn(),
  resetCollection: vi.fn(),
  buildKeywordFilter: vi.fn(),
  updateRecord: vi.fn()
}))

vi.mock('../src/lib/maintenance/operations.js', () => ({
  markDeprecated: vi.fn()
}))

vi.mock('../src/lib/lancedb-client.js', () => ({
  ensureClient: vi.fn()
}))

vi.mock('@claude-memory/core', async () => {
  const actual = await vi.importActual<typeof import('@claude-memory/core')>('@claude-memory/core')
  return {
    ...actual,
    mergeNearMisses: vi.fn()
  }
})

vi.mock('../src/lib/retrieval.js', () => ({
  retrieveContext: vi.fn()
}))

vi.mock('../src/lib/token-usage-events.js', () => ({
  getTokenUsageActivity: vi.fn()
}))

vi.mock('../src/lib/injection-review.js', () => ({
  reviewInjection: vi.fn(),
  reviewInjectionStreaming: vi.fn()
}))

vi.mock('../src/lib/extraction-log.js', async () => {
  const actual = await vi.importActual<typeof import('../src/lib/extraction-log.js')>('../src/lib/extraction-log.js')
  return {
    ...actual,
    getExtractionRun: vi.fn(),
    listExtractionRuns: vi.fn(),
    listInProgressExtractions: vi.fn(() => []),
    deleteExtractionRun: vi.fn()
  }
})

vi.mock('../src/lib/extraction-review.js', () => ({
  reviewExtraction: vi.fn(),
  reviewExtractionStreaming: vi.fn()
}))

vi.mock('../src/lib/review-storage.js', () => ({
  deleteReview: vi.fn(),
  getInjectionReview: vi.fn(),
  hasInjectionReview: vi.fn(),
  getReview: vi.fn(),
  getMaintenanceReview: vi.fn(),
  saveInjectionReview: vi.fn(),
  saveReview: vi.fn(),
  saveMaintenanceReview: vi.fn()
}))

vi.mock('../src/lib/session-tracking.js', () => ({
  dedupeInjectedMemories: vi.fn(),
  listAllSessions: vi.fn(),
  loadSessionTracking: vi.fn()
}))

vi.mock('../src/lib/maintenance-review.js', () => ({
  reviewMaintenanceResult: vi.fn(),
  reviewMaintenanceResultStreaming: vi.fn()
}))

vi.mock('../src/lib/maintenance-api.js', () => ({
  MAINTENANCE_OPERATIONS: ['promotion-suggestions', 'cleanup'],
  AUTO_MAINTENANCE_OPERATIONS: ['cleanup'],
  MAINTENANCE_OPERATION_DEFINITIONS: [
    { key: 'promotion-suggestions', label: 'Promotion Suggestions', allowExecute: false },
    { key: 'cleanup', label: 'Cleanup', allowExecute: true }
  ],
  compactTableSafely: vi.fn(async () => {}),
  runAllMaintenance: vi.fn(),
  runMaintenanceOperation: vi.fn()
}))

const mockedLoadSettings = vi.mocked(loadSettings)
const mockedEmbed = vi.mocked(embed)
const mockedSearchRankedCandidates = vi.mocked(searchRankedCandidates)
const mockedSaveSettings = vi.mocked(saveSettings)
const mockedResetSettings = vi.mocked(resetSettings)
const mockedGetDefaultSettings = vi.mocked(getDefaultSettings)
const mockedGetDefaultMaintenanceSettings = vi.mocked(getDefaultMaintenanceSettings)
const mockedValidateSettingValue = vi.mocked(validateSettingValue)
const mockedCoerceRetrievalSettings = vi.mocked(coerceRetrievalSettings)
const mockedGetInstallationStatus = vi.mocked(getInstallationStatus)
const mockedGetHookStatus = vi.mocked(getHookStatus)
const mockedInstallAll = vi.mocked(installAll)
const mockedInstallHooks = vi.mocked(installHooks)
const mockedUninstallAll = vi.mocked(uninstallAll)
const mockedUninstallHooks = vi.mocked(uninstallHooks)
const mockedCountRecords = vi.mocked(countRecords)
const mockedQueryRecords = vi.mocked(queryRecords)
const mockedFetchRecordsByIds = vi.mocked(fetchRecordsByIds)
const mockedGetRecord = vi.mocked(getRecord)
const mockedDeleteRecord = vi.mocked(deleteRecord)
const mockedDeleteRecordsByIds = vi.mocked(deleteRecordsByIds)
const mockedResetCollection = vi.mocked(resetCollection)
const mockedHybridSearch = vi.mocked(hybridSearch)
const mockedEnsureClient = vi.mocked(ensureClient)
const mockedInsertRecord = vi.mocked(insertRecord)
const mockedUpdateRecord = vi.mocked(updateRecord)
const mockedPatchRecordsByIds = vi.mocked(patchRecordsByIds)
const mockedMarkDeprecated = vi.mocked(markDeprecated)
const mockedIterateRecords = vi.mocked(iterateRecords)
const mockedBuildKeywordFilter = vi.mocked(buildKeywordFilter)
const mockedEscapeFilterValue = vi.mocked(escapeFilterValue)
const mockedGetRecordStats = vi.mocked(getRecordStats)
const mockedMergeNearMisses = vi.mocked(mergeNearMisses)
const mockedRetrieveContext = vi.mocked(retrieveContext)
const mockedGetTokenUsageActivity = vi.mocked(getTokenUsageActivity)
const mockedReviewInjection = vi.mocked(reviewInjection)
const mockedReviewInjectionStreaming = vi.mocked(reviewInjectionStreaming)
const mockedListAllSessions = vi.mocked(listAllSessions)
const mockedLoadSessionTracking = vi.mocked(loadSessionTracking)
const mockedDedupeInjectedMemories = vi.mocked(dedupeInjectedMemories)
const mockedGetInjectionReview = vi.mocked(getInjectionReview)
const mockedHasInjectionReview = vi.mocked(hasInjectionReview)
const mockedGetExtractionRun = vi.mocked(getExtractionRun)
const mockedListExtractionRuns = vi.mocked(listExtractionRuns)
const mockedListInProgressExtractions = vi.mocked(listInProgressExtractions)
const mockedDeleteExtractionRun = vi.mocked(deleteExtractionRun)
const mockedReviewExtraction = vi.mocked(reviewExtraction)
const mockedReviewExtractionStreaming = vi.mocked(reviewExtractionStreaming)
const mockedDeleteReview = vi.mocked(deleteReview)
const mockedGetReview = vi.mocked(getReview)
const mockedSaveReview = vi.mocked(saveReview)
const mockedGetMaintenanceReview = vi.mocked(getMaintenanceReview)
const mockedSaveMaintenanceReview = vi.mocked(saveMaintenanceReview)
const mockedReviewMaintenanceResult = vi.mocked(reviewMaintenanceResult)
const mockedReviewMaintenanceResultStreaming = vi.mocked(reviewMaintenanceResultStreaming)
const mockedRunAllMaintenance = vi.mocked(runAllMaintenance)
const mockedRunMaintenanceOperation = vi.mocked(runMaintenanceOperation)

const DEFAULT_SETTINGS = { maxRecords: 5, includeDeprecated: false }
const DEFAULT_MAINTENANCE = { retentionDays: 7 }

const makeAsyncIterable = <T,>(items: T[]): AsyncIterable<T> => ({
  async *[Symbol.asyncIterator]() {
    for (const item of items) {
      yield item
    }
  }
})

const buildApp = (overrides: Partial<{
  configRoot: string
  installationRoot: string
  config: typeof DEFAULT_CONFIG
  memoryTypes: string[]
  suggestionAllowedRoots: string[]
  claudeSettingsPath: string
  claudeConfigPath: string
}> = {}) => {
  const context = {
    configRoot: overrides.configRoot ?? '/tmp',
    installationRoot: overrides.installationRoot ?? '/claude-memory',
    config: overrides.config ?? DEFAULT_CONFIG,
    memoryTypes: overrides.memoryTypes ?? ['command', 'error'],
    suggestionAllowedRoots: overrides.suggestionAllowedRoots ?? ['/tmp'],
    claudeSettingsPath: overrides.claudeSettingsPath ?? '/tmp/settings.json',
    claudeConfigPath: overrides.claudeConfigPath ?? '/tmp/.claude.json'
  }

  const app = express()
  app.use(express.json())
  app.use(createSettingsRouter())
  app.use(createInstallationRouter(context))
  app.use(createMemoryRouter(context))
  app.use(createPreviewRouter(context))
  app.use(createSessionsRouter(context))
  app.use(createExtractionsRouter(context))
  app.use(createMaintenanceRouter(context))

  return { app, context }
}

const buildNewFileDiff = (target: string, lines: string[]): string => {
  return [
    `diff --git a/${target} b/${target}`,
    '--- /dev/null',
    `+++ b/${target}`,
    '@@ -0,0 +1,0 @@',
    ...lines.map(line => `+${line}`)
  ].join('\n')
}

const buildEditDiff = (target: string, contextLines: string[], addedLines: string[]): string => {
  const oldCount = contextLines.length
  const newCount = contextLines.length + addedLines.length
  return [
    `diff --git a/${target} b/${target}`,
    `--- a/${target}`,
    `+++ b/${target}`,
    `@@ -1,${oldCount} +1,${newCount} @@`,
    ...contextLines.map(line => ` ${line}`),
    ...addedLines.map(line => `+${line}`)
  ].join('\n')
}

const buildMemoryPayload = (overrides: Record<string, unknown>): Record<string, unknown> => ({
  id: 'mem-1',
  timestamp: 1700000000000,
  sourceExcerpt: 'Excerpt evidence.',
  ...overrides
})

const DAY_MS = 24 * 60 * 60 * 1000

const buildExtractionRun = (overrides: Partial<ExtractionRun> = {}): ExtractionRun => ({
  runId: 'run-1',
  sessionId: 'session-1',
  transcriptPath: '/tmp/session.jsonl',
  timestamp: Date.now(),
  recordCount: 0,
  parseErrorCount: 0,
  extractedRecordIds: [],
  duration: 0,
  ...overrides
})

const ALL_MEMORY_TYPES = ['command', 'error', 'discovery', 'procedure', 'warning']

beforeEach(() => {
  vi.clearAllMocks()
  mockedLoadSettings.mockReturnValue({ ...DEFAULT_SETTINGS })
  mockedEmbed.mockResolvedValue([0.1, 0.2, 0.3])
  mockedSearchRankedCandidates.mockResolvedValue({
    results: [],
    nearMisses: [],
    rawKeywordMatchIds: new Set(),
    rawKeywordQualificationScores: new Map()
  })
  mockedSaveSettings.mockResolvedValue(undefined)
  mockedResetSettings.mockResolvedValue(undefined)
  mockedGetDefaultSettings.mockReturnValue({ ...DEFAULT_SETTINGS })
  mockedGetDefaultMaintenanceSettings.mockReturnValue({ ...DEFAULT_MAINTENANCE })
  mockedValidateSettingValue.mockReturnValue({ ok: true, normalized: 8 })
  mockedCoerceRetrievalSettings.mockImplementation((override, base) => ({ ...base, ...override }))
  mockedGetInstallationStatus.mockReturnValue({ hooks: { ok: true }, commands: { ok: true } })
  mockedGetHookStatus.mockReturnValue({ prePrompt: true })
  mockedInstallAll.mockReturnValue({ hooks: { ok: true }, commands: { ok: true } })
  mockedInstallHooks.mockReturnValue({ prePrompt: true })
  mockedUninstallAll.mockReturnValue({ hooks: { ok: false }, commands: { ok: false } })
  mockedUninstallHooks.mockReturnValue({ prePrompt: false })
  mockedCountRecords.mockResolvedValue(0)
  mockedQueryRecords.mockResolvedValue([])
  mockedFetchRecordsByIds.mockResolvedValue([])
  mockedGetRecord.mockResolvedValue(null)
  mockedDeleteRecord.mockResolvedValue(undefined)
  mockedDeleteRecordsByIds.mockResolvedValue(0)
  mockedResetCollection.mockResolvedValue(undefined)
  mockedHybridSearch.mockResolvedValue([])
  mockedEnsureClient.mockResolvedValue({} as any)
  mockedInsertRecord.mockResolvedValue(undefined)
  mockedUpdateRecord.mockResolvedValue(true)
  mockedPatchRecordsByIds.mockResolvedValue(1)
  mockedMarkDeprecated.mockResolvedValue(true)
  mockedIterateRecords.mockReturnValue(makeAsyncIterable([]))
  mockedBuildKeywordFilter.mockImplementation((_query, baseFilter) => baseFilter)
  mockedEscapeFilterValue.mockImplementation(value => String(value))
  mockedGetRecordStats.mockResolvedValue(new Map())
  mockedMergeNearMisses.mockImplementation((target, incoming) => {
    for (const entry of incoming) {
      const id = entry?.record?.record?.id ?? entry?.record?.id ?? 'unknown'
      const existing = target.get(id)
      if (existing) {
        existing.exclusionReasons.push(...entry.exclusionReasons)
      } else {
        target.set(id, { record: entry.record, exclusionReasons: [...entry.exclusionReasons] })
      }
    }
  })
  mockedRetrieveContext.mockResolvedValue({
    context: null,
    signals: { commands: [], errors: [] },
    results: [],
    injectedRecords: [],
    timedOut: false
  })
  mockedGetTokenUsageActivity.mockReturnValue({
    period: 'day',
    source: 'all',
    buckets: []
  })
  mockedReviewInjection.mockResolvedValue({ status: 'ok' })
  mockedReviewInjectionStreaming.mockResolvedValue({ status: 'ok' })
  mockedListAllSessions.mockReturnValue([])
  mockedLoadSessionTracking.mockReturnValue(null)
  mockedDedupeInjectedMemories.mockImplementation(memories => memories)
  mockedGetInjectionReview.mockReturnValue(null)
  mockedHasInjectionReview.mockResolvedValue(false)
  mockedGetExtractionRun.mockReturnValue(null)
  mockedListExtractionRuns.mockReturnValue([])
  mockedListInProgressExtractions.mockReturnValue([])
  mockedReviewExtraction.mockResolvedValue({ status: 'ok' })
  mockedReviewExtractionStreaming.mockResolvedValue({ status: 'ok' })
  mockedGetReview.mockReturnValue(null)
  mockedSaveReview.mockResolvedValue(undefined)
  mockedGetMaintenanceReview.mockReturnValue(null)
  mockedSaveMaintenanceReview.mockResolvedValue(undefined)
  mockedReviewMaintenanceResult.mockResolvedValue({ status: 'ok' })
  mockedReviewMaintenanceResultStreaming.mockResolvedValue({ status: 'ok' })
  mockedRunAllMaintenance.mockResolvedValue([{ operation: 'promotion-suggestions', ok: true }])
  mockedRunMaintenanceOperation.mockResolvedValue({ operation: 'promotion-suggestions', ok: true })
})

describe('settings routes', () => {
  it('returns current settings and defaults', async () => {
    const { app } = buildApp()

    const settingsRes = await request(app).get('/api/settings')
    expect(settingsRes.status).toBe(200)
    expect(settingsRes.body).toEqual(DEFAULT_SETTINGS)

    const defaultsRes = await request(app).get('/api/settings/defaults')
    expect(defaultsRes.status).toBe(200)
    expect(defaultsRes.body).toEqual({
      settings: DEFAULT_SETTINGS,
      maintenance: DEFAULT_MAINTENANCE
    })
  })

  it('validates settings payloads', async () => {
    const { app } = buildApp()

    const badPut = await request(app).put('/api/settings').send(['nope'])
    expect(badPut.status).toBe(400)
    expect(badPut.body).toEqual({ error: 'Settings payload must be an object' })

    mockedValidateSettingValue.mockReturnValueOnce({ ok: false, error: 'Invalid value' })
    const badPatch = await request(app)
      .patch('/api/settings')
      .send({ setting: 'maxRecords', value: 'bad' })
    expect(badPatch.status).toBe(400)
    expect(badPatch.body).toEqual({ error: 'Invalid value' })
  })

  it('updates a single setting with normalization', async () => {
    mockedLoadSettings.mockReturnValueOnce({ maxRecords: 12 })
    mockedValidateSettingValue.mockReturnValueOnce({ ok: true, normalized: 12 })

    const { app } = buildApp()
    const res = await request(app)
      .patch('/api/settings')
      .send({ setting: 'maxRecords', value: '12' })

    expect(res.status).toBe(200)
    expect(res.body).toEqual({ maxRecords: 12 })
    expect(mockedSaveSettings).toHaveBeenCalled()
  })
})

describe('installation routes', () => {
  it('uses the canonical installation root instead of the project config root', async () => {
    const { app } = buildApp({
      configRoot: '/memory-project',
      installationRoot: '/canonical/claude-memory'
    })

    const status = await request(app).get('/api/installation/status')
    const install = await request(app).post('/api/hooks/install')

    expect(status.status).toBe(200)
    expect(install.status).toBe(200)
    expect(mockedGetInstallationStatus).toHaveBeenCalledWith(
      '/tmp/settings.json',
      '/canonical/claude-memory',
      '/tmp/.claude.json'
    )
    expect(mockedInstallHooks).toHaveBeenCalledWith(
      '/tmp/settings.json',
      '/canonical/claude-memory'
    )
  })

  it('returns permission errors with 403', async () => {
    const error = new Error('nope') as NodeJS.ErrnoException
    error.code = 'EACCES'
    mockedGetInstallationStatus.mockImplementationOnce(() => {
      throw error
    })

    const { app } = buildApp()
    const res = await request(app).get('/api/installation/status')

    expect(res.status).toBe(403)
    expect(res.body).toEqual({ error: 'Permission denied' })
  })

  it('surfaces installer errors without stack traces', async () => {
    mockedInstallHooks.mockImplementationOnce(() => {
      throw new ClaudeSettingsError('Bad settings')
    })

    const { app } = buildApp()
    const res = await request(app).post('/api/hooks/install')

    expect(res.status).toBe(500)
    expect(res.body).toEqual({ error: 'Bad settings' })
  })
})

describe('memory routes', () => {
  const insertCases = [
    {
      label: 'command',
      id: 'cmd-1',
      payload: buildMemoryPayload({
        id: 'cmd-1',
        type: 'command',
        command: 'ls -la',
        exitCode: '0',
        outcome: 'success',
        context: { project: 'proj', cwd: '/tmp', intent: 'list files' }
      }),
      expected: {
        id: 'cmd-1',
        type: 'command',
        exitCode: 0,
        outcome: 'success'
      }
    },
    {
      label: 'error',
      id: 'err-1',
      payload: buildMemoryPayload({
        id: 'err-1',
        type: 'error',
        errorText: 'boom',
        errorType: 'TypeError',
        resolution: 'restart',
        context: { project: 'proj' }
      }),
      expected: {
        id: 'err-1',
        type: 'error',
        errorText: 'boom'
      }
    },
    {
      label: 'discovery',
      id: 'disc-1',
      payload: buildMemoryPayload({
        id: 'disc-1',
        type: 'discovery',
        what: 'feature flag enabled',
        where: 'config',
        evidence: 'observed in logs',
        confidence: 'verified'
      }),
      expected: {
        id: 'disc-1',
        type: 'discovery',
        confidence: 'verified'
      }
    },
    {
      label: 'procedure',
      id: 'proc-1',
      payload: buildMemoryPayload({
        id: 'proc-1',
        type: 'procedure',
        name: 'Run checks',
        steps: ['npm test', 'npm run build'],
        context: { project: 'proj' }
      }),
      expected: {
        id: 'proc-1',
        type: 'procedure',
        name: 'Run checks'
      }
    },
    {
      label: 'warning',
      id: 'warn-1',
      payload: buildMemoryPayload({
        id: 'warn-1',
        type: 'warning',
        avoid: 'manual edits',
        useInstead: 'use the formatter',
        reason: 'ensures consistent output',
        severity: 'warning'
      }),
      expected: {
        id: 'warn-1',
        type: 'warning',
        severity: 'warning'
      }
    }
  ]

  it('coerces pagination parameters', async () => {
    const { app } = buildApp()
    const res = await request(app).get('/api/memories?limit=oops&offset=-10')

    expect(res.status).toBe(200)
    expect(res.body.limit).toBe(100)
    expect(res.body.offset).toBe(0)
  })

  it('returns 404 for unknown memory', async () => {
    const { app } = buildApp()
    const res = await request(app).get('/api/memories/missing')

    expect(res.status).toBe(404)
    expect(res.body).toEqual({ error: 'Memory not found' })
  })

  it('deletes memories when found', async () => {
    mockedGetRecord.mockResolvedValueOnce({ id: 'mem-1' })

    const { app } = buildApp()
    const res = await request(app).delete('/api/memories/mem-1')

    expect(res.status).toBe(200)
    expect(res.body).toEqual({ success: true })
  })

  it.each(insertCases)('inserts %s records', async ({ id, payload, expected }) => {
    const { app } = buildApp({ memoryTypes: ALL_MEMORY_TYPES })
    const res = await request(app).post('/api/memories').send(payload)

    expect(res.status).toBe(201)
    expect(res.body).toEqual({ id, success: true })
    expect(mockedInsertRecord).toHaveBeenCalledWith(expect.objectContaining(expected), expect.anything())
  })

  it('inserts deprecated requests as active before routing through markDeprecated', async () => {
    const { app } = buildApp({ memoryTypes: ALL_MEMORY_TYPES })
    const payload = buildMemoryPayload({
      type: 'discovery',
      what: 'old fact',
      where: 'docs',
      evidence: 'manual entry',
      confidence: 'verified',
      deprecated: true
    })

    const res = await request(app).post('/api/memories').send(payload)

    expect(res.status).toBe(201)
    expect(mockedInsertRecord).toHaveBeenCalledWith(
      expect.objectContaining({ id: 'mem-1', deprecated: false }),
      expect.anything()
    )
    expect(mockedMarkDeprecated).toHaveBeenCalledWith('mem-1', expect.anything(), { reason: 'manual:dashboard' })
  })

  it('rolls back inserted memories when manual deprecation metadata write fails', async () => {
    mockedMarkDeprecated.mockResolvedValueOnce(false)
    const { app } = buildApp({ memoryTypes: ALL_MEMORY_TYPES })
    const payload = buildMemoryPayload({
      type: 'discovery',
      what: 'old fact',
      where: 'docs',
      evidence: 'manual entry',
      confidence: 'verified',
      deprecated: true
    })

    const res = await request(app).post('/api/memories').send(payload)

    expect(res.status).toBe(500)
    expect(mockedDeleteRecord).toHaveBeenCalledWith('mem-1', expect.anything())
  })

  it('rejects missing sourceExcerpt', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .post('/api/memories')
      .send({
        type: 'error',
        errorText: 'boom',
        errorType: 'TypeError',
        resolution: 'restart',
        context: { project: 'proj' }
      })

    expect(res.status).toBe(400)
    expect(res.body).toEqual({ error: 'sourceExcerpt required' })
  })

  it('rejects invalid types', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .post('/api/memories')
      .send({ type: 'nope', sourceExcerpt: 'Excerpt evidence.' })

    expect(res.status).toBe(400)
    expect(res.body.error).toContain('Invalid or missing type')
  })

  it('rejects invalid embedding dimensions', async () => {
    const { app } = buildApp({ memoryTypes: ALL_MEMORY_TYPES })
    const res = await request(app)
      .post('/api/memories')
      .send({
        type: 'discovery',
        sourceExcerpt: 'Excerpt evidence.',
        embedding: [0.1, 0.2]
      })

    expect(res.status).toBe(400)
    expect(res.body).toEqual({ error: `embedding must be length ${EMBEDDING_DIM}` })
  })

  it('rejects invalid embedding payloads', async () => {
    const { app } = buildApp({ memoryTypes: ALL_MEMORY_TYPES })
    const res = await request(app)
      .post('/api/memories')
      .send({
        type: 'discovery',
        sourceExcerpt: 'Excerpt evidence.',
        embedding: 'nope'
      })

    expect(res.status).toBe(400)
    expect(res.body).toEqual({ error: 'embedding must be an array of numbers' })
  })

  it('honors collection override header for memories', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .get('/api/memories')
      .set('X-LanceDB-Table', 'test-collection')

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('honors collection override header for memory detail', async () => {
    mockedGetRecord.mockResolvedValueOnce({ id: 'mem-1', type: 'command' })

    const { app } = buildApp()
    const res = await request(app)
      .get('/api/memories/mem-1')
      .set('X-LanceDB-Table', 'test-collection')

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('honors collection override header for memory deletes', async () => {
    mockedGetRecord.mockResolvedValueOnce({ id: 'mem-1' })

    const { app } = buildApp()
    const res = await request(app)
      .delete('/api/memories/mem-1')
      .set('X-LanceDB-Table', 'test-collection')

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('honors collection override header for memory inserts', async () => {
    const { app } = buildApp({ memoryTypes: ALL_MEMORY_TYPES })
    const payload = buildMemoryPayload({
      type: 'discovery',
      what: 'feature flag enabled',
      where: 'config',
      evidence: 'observed in logs',
      confidence: 'verified'
    })
    const res = await request(app)
      .post('/api/memories')
      .set('X-LanceDB-Table', 'test-collection')
      .send(payload)

    expect(res.status).toBe(201)
    expect(mockedInsertRecord).toHaveBeenCalledTimes(1)
    expect(mockedInsertRecord.mock.calls[0]?.[1]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('honors collection override header for stats', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .get('/api/stats')
      .set('X-LanceDB-Table', 'test-collection')

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('returns token usage activity with default query params', async () => {
    const { app } = buildApp()
    const res = await request(app).get('/api/token-usage')

    expect(res.status).toBe(200)
    expect(res.body).toEqual({ period: 'day', source: 'all', buckets: [] })
    expect(mockedGetTokenUsageActivity).toHaveBeenCalledWith('day', {
      limit: 30,
      source: 'all',
      collection: DEFAULT_CONFIG.lancedb.table
    })
  })

  it('passes period, limit, and source query params to token usage activity', async () => {
    mockedGetTokenUsageActivity.mockReturnValueOnce({
      period: 'week',
      source: 'haiku-query',
      buckets: [{
        start: 1707091200000,
        end: 1707696000000,
        totalTokens: 24,
        inputTokens: 18,
        outputTokens: 6,
        cacheCreationInputTokens: 0,
        cacheReadInputTokens: 0
      }]
    })

    const { app } = buildApp()
    const res = await request(app)
      .get('/api/token-usage?period=week&limit=5&source=haiku-query')
      .set('X-LanceDB-Table', 'test-collection')

    expect(res.status).toBe(200)
    expect(res.body.period).toBe('week')
    expect(res.body.source).toBe('haiku-query')
    expect(mockedGetTokenUsageActivity).toHaveBeenLastCalledWith('week', {
      limit: 5,
      source: 'haiku-query',
      collection: 'test-collection'
    })
  })

  it('accepts maintenance as a token usage source', async () => {
    mockedGetTokenUsageActivity.mockReturnValueOnce({
      period: 'day',
      source: 'maintenance',
      buckets: []
    })

    const { app } = buildApp()
    const res = await request(app).get('/api/token-usage?source=maintenance')

    expect(res.status).toBe(200)
    expect(res.body.source).toBe('maintenance')
    expect(mockedGetTokenUsageActivity).toHaveBeenLastCalledWith('day', {
      limit: 30,
      source: 'maintenance',
      collection: DEFAULT_CONFIG.lancedb.table
    })
  })

  it('honors collection override header for search', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .get('/api/search?q=check')
      .set('X-LanceDB-Table', 'test-collection')

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('honors collection override header for reset collection', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .post('/api/reset-collection')
      .set('X-LanceDB-Table', 'test-collection')

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('requires a query for search', async () => {
    const { app } = buildApp()
    const res = await request(app).get('/api/search')

    expect(res.status).toBe(400)
    expect(res.body).toEqual({ error: 'Query required' })
  })

  it('returns search results with trimmed query', async () => {
    mockedCountRecords.mockResolvedValueOnce(1)
    mockedSearchRankedCandidates.mockResolvedValueOnce({
      results: [{
        record: { id: 'rec-1', type: 'command', embedding: [0.1, 0.2, 0.3] },
        score: 0.9,
        similarity: 0.92,
        keywordMatch: true
      }],
      nearMisses: [],
      rawKeywordMatchIds: new Set(['rec-1']),
      rawKeywordQualificationScores: new Map()
    })

    const { app } = buildApp()
    const res = await request(app).get('/api/search?q=%20find%20me%20')

    expect(res.status).toBe(200)
    expect(res.body.query).toBe('find me')
    expect(res.body.results).toHaveLength(1)
    expect(res.body.results[0]).toMatchObject({
      record: { id: 'rec-1', type: 'command' },
      score: 0.9,
      similarity: 0.92,
      keywordMatch: true
    })
    expect(res.body.results[0].record).not.toHaveProperty('embedding')
    expect(res.text).not.toContain('"embedding"')
    expect(mockedEmbed).toHaveBeenCalledWith('find me', expect.anything())
    expect(mockedSearchRankedCandidates).toHaveBeenCalledWith(expect.objectContaining({
      rawKeywordQueries: ['find me'],
      embeddings: [[0.1, 0.2, 0.3]],
      sourceLimit: 63,
      resultLimit: 21
    }))
  })

  it('returns a generic error when listing fails', async () => {
    mockedQueryRecords.mockRejectedValueOnce(new Error('db down'))

    const { app } = buildApp()
    const res = await request(app).get('/api/memories')

    expect(res.status).toBe(500)
    expect(res.body).toEqual({ error: 'Failed to list memories' })
  })
})

describe('dashboard chat tools', () => {
  it('routes deprecated=true updates through atomic patchMany deprecation', async () => {
    mockedGetRecord.mockResolvedValue({ id: 'mem-1', type: 'command', deprecated: true })

    const result = await executeChatTool(
      'update_memory',
      { id: 'mem-1', deprecated: true },
      { config: DEFAULT_CONFIG }
    )

    expect(result.isError).toBeFalsy()
    expect(mockedUpdateRecord).not.toHaveBeenCalled()
    expect(mockedPatchRecordsByIds).toHaveBeenCalledWith(
      ['mem-1'],
      expect.objectContaining({
        deprecated: true,
        deprecatedAt: expect.any(Number),
        deprecatedReason: 'manual:dashboard'
      }),
      DEFAULT_CONFIG
    )
  })
})

describe('preview routes', () => {
  it('requires a prompt', async () => {
    const { app } = buildApp()
    const res = await request(app).post('/api/preview').send({ cwd: '/tmp' })

    expect(res.status).toBe(400)
    expect(res.body).toEqual({ error: 'Prompt required' })
  })

  it('includes diagnostics when requested', async () => {
    const scored = {
      record: { id: 'rec-1', type: 'command', embedding: [0.1, 0.2, 0.3] },
      score: 0.8,
      similarity: 0.81,
      keywordMatch: true,
      via: { parentId: 'parent-1', kind: 'relates_to', hop: 1 },
      suppression: { suppressed: true, mode: 'soft', originalScore: 1.6 }
    }
    const nearMiss = {
      record: scored,
      exclusionReasons: [{ reason: 'score', threshold: 0.9, actual: 0.8, gap: 0.1 }]
    }
    mockedRetrieveContext.mockResolvedValueOnce({
      context: 'ctx',
      signals: { commands: [], errors: [] },
      results: [scored],
      injectedRecords: [scored.record],
      timedOut: false,
      diagnostics: {
        search: { qualified: [], nearMisses: [nearMiss] },
        context: { context: 'ctx', injectedRecords: [scored], exclusions: [nearMiss] }
      }
    })

    const { app } = buildApp()
    const res = await request(app)
      .post('/api/preview?diagnostic=true')
      .send({ prompt: 'hello', cwd: '/tmp', settings: { maxRecords: 3 } })

    expect(res.status).toBe(200)
    expect(res.body.results).toHaveLength(1)
    expect(res.body.results[0].via).toEqual(scored.via)
    expect(res.body.results[0].suppression).toEqual(scored.suppression)
    expect(res.body.injected[0].via).toEqual(scored.via)
    expect(res.body.nearMisses).toHaveLength(1)
    expect(res.body.injected).toHaveLength(1)
    expect(res.body.results[0].record).not.toHaveProperty('embedding')
    expect(res.body.injectedRecords[0]).not.toHaveProperty('embedding')
    expect(res.body.injected[0].record).not.toHaveProperty('embedding')
    expect(res.body.nearMisses[0].record.record).not.toHaveProperty('embedding')
    expect(res.text).not.toContain('"embedding"')
  })

  it('honors collection override header for preview', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .post('/api/preview')
      .set('X-LanceDB-Table', 'test-collection')
      .send({ prompt: 'hello', cwd: '/tmp' })

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })
})

describe('sessions routes', () => {
  it('returns sessions with stats', async () => {
    mockedListAllSessions.mockReturnValueOnce([
      {
        sessionId: 'session-1',
        memories: [
          { id: 'mem-1', injectedAt: 1 },
          { id: 'mem-1', injectedAt: 2 }
        ]
      }
    ])
    mockedDedupeInjectedMemories.mockImplementationOnce(memories => [memories[memories.length - 1]])
    mockedGetRecordStats.mockResolvedValueOnce(new Map([['mem-1', { retrievalCount: 2 }]]))

    const { app } = buildApp()
    const res = await request(app).get('/api/sessions')

    expect(res.status).toBe(200)
    expect(res.body.sessions).toHaveLength(1)
    expect(res.body.sessions[0].memories[0].stats).toEqual({ retrievalCount: 2 })
  })

  it('honors collection override header for sessions', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .get('/api/sessions')
      .set('X-LanceDB-Table', 'test-collection')

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('honors collection override header for session reviews', async () => {
    mockedLoadSessionTracking.mockReturnValueOnce({ sessionId: 'session-1' })

    const { app } = buildApp()
    const res = await request(app)
      .post('/api/sessions/session-1/review')
      .set('X-LanceDB-Table', 'test-collection')
      .send({})

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('streams injection review responses', async () => {
    mockedLoadSessionTracking.mockReturnValueOnce({ sessionId: 'session-1' })
    mockedReviewInjectionStreaming.mockImplementationOnce(async (_sessionId, _config, onThinking) => {
      onThinking('thinking...')
      return { sessionId: 'session-1', status: 'ok' }
    })

    const { app } = buildApp()
    const res = await request(app)
      .post('/api/sessions/session-1/review?stream=true')
      .send({})

    expect(res.status).toBe(200)
    expect(res.headers['content-type']).toContain('text/event-stream')
    expect(res.text).toContain('data: {"thinking":"thinking..."}\n\n')
    expect(res.text).toContain('data: {"result":{"sessionId":"session-1","status":"ok"}}\n\n')
    expect(res.text).toContain('data: [DONE]\n\n')
  })

  it('closes streams on review errors', async () => {
    mockedLoadSessionTracking.mockReturnValueOnce({ sessionId: 'session-1' })
    mockedReviewInjectionStreaming.mockImplementationOnce(async () => {
      throw new Error('Review failed')
    })

    const { app } = buildApp()
    const res = await request(app)
      .post('/api/sessions/session-1/review?stream=true')
      .send({})

    expect(res.status).toBe(200)
    expect(res.text).toContain('data: {"error":"Review failed"}\n\n')
    expect(res.text).toContain('data: [DONE]\n\n')
  })
})

describe('extractions routes', () => {
  it('returns collection-aware extraction warnings', async () => {
    mockedListExtractionRuns.mockReturnValueOnce([])

    const { app } = buildApp()
    const res = await request(app)
      .get('/api/extractions/warnings')
      .set('X-LanceDB-Table', 'test-collection')

    expect(res.status).toBe(200)
    expect(res.body.collection).toBe('test-collection')
    expect(res.body.warnings).toEqual([])
    expect(mockedListExtractionRuns).toHaveBeenCalledWith('test-collection')
  })

  it('warns for recent rate-limited extraction runs', async () => {
    const now = Date.now()
    mockedListExtractionRuns.mockReturnValueOnce([
      buildExtractionRun({
        runId: 'rate-code',
        timestamp: now - 1000,
        error: { kind: 'api_error', code: 'rate_limit_error', message: 'rate limited' }
      }),
      buildExtractionRun({
        runId: 'rate-status',
        timestamp: now - 2000,
        error: { kind: 'api_error', status: 429, message: 'gateway rate limited' }
      })
    ])

    const { app } = buildApp()
    const res = await request(app).get('/api/extractions/warnings')

    expect(res.status).toBe(200)
    expect(res.body.warnings).toEqual(expect.arrayContaining([
      expect.objectContaining({
        id: 'rate_limited',
        severity: 'warning',
        count: 2,
        latestRunId: 'rate-code'
      })
    ]))
  })

  it('warns critically for recent auth extraction failures', async () => {
    const now = Date.now()
    mockedListExtractionRuns.mockReturnValueOnce([
      buildExtractionRun({
        runId: 'no-auth',
        timestamp: now - 1000,
        error: { kind: 'no_auth', message: 'No auth' }
      }),
      buildExtractionRun({
        runId: 'forbidden',
        timestamp: now - 2000,
        error: { kind: 'api_error', status: 403, message: 'Forbidden' }
      })
    ])

    const { app } = buildApp()
    const res = await request(app).get('/api/extractions/warnings')

    expect(res.status).toBe(200)
    expect(res.body.warnings).toEqual(expect.arrayContaining([
      expect.objectContaining({
        id: 'auth',
        severity: 'critical',
        count: 2,
        latestRunId: 'no-auth'
      })
    ]))
  })

  it('warns for recent record store failures', async () => {
    const now = Date.now()
    mockedListExtractionRuns.mockReturnValueOnce([
      buildExtractionRun({
        runId: 'store-failed',
        timestamp: now - 1000,
        failedRecordCount: 3,
        extractedRecords: [{
          id: 'failed-record',
          type: 'discovery',
          summary: 'Failed record',
          outcome: 'failed',
          storeError: 'Embedding request failed'
        }]
      })
    ])

    const { app } = buildApp()
    const res = await request(app).get('/api/extractions/warnings')

    expect(res.status).toBe(200)
    expect(res.body.warnings).toEqual(expect.arrayContaining([
      expect.objectContaining({
        id: 'record_store_failures',
        severity: 'warning',
        count: 3,
        latestRunId: 'store-failed'
      })
    ]))
  })

  it('uses run status classification for high failure rate math', async () => {
    const now = Date.now()
    mockedListExtractionRuns.mockReturnValueOnce([
      buildExtractionRun({
        runId: 'legacy-failed',
        timestamp: now - 1000,
        skipReason: 'no_records',
        error: { kind: 'api_error', message: 'upstream failed' }
      }),
      buildExtractionRun({
        runId: 'partial-success',
        timestamp: now - 2000,
        recordCount: 1,
        extractedRecordIds: ['record-1'],
        error: { kind: 'max_tokens', maxTokens: 64000 }
      }),
      buildExtractionRun({
        runId: 'plain-failed',
        timestamp: now - 3000,
        error: { kind: 'api_error', status: 500, message: 'Internal error' }
      }),
      buildExtractionRun({
        runId: 'completed',
        timestamp: now - 4000,
        recordCount: 1,
        extractedRecordIds: ['record-2']
      })
    ])

    const { app } = buildApp()
    const res = await request(app).get('/api/extractions/warnings')
    const warning = res.body.warnings.find((entry: { id: string }) => entry.id === 'high_failure_rate')

    expect(res.status).toBe(200)
    expect(warning).toMatchObject({
      severity: 'warning',
      count: 2,
      details: {
        failedRuns: 2,
        analyzedRecentRuns: 4
      }
    })
  })

  it('escalates high failure rate when all analyzed recent runs failed', async () => {
    const now = Date.now()
    mockedListExtractionRuns.mockReturnValueOnce([
      buildExtractionRun({
        runId: 'failed-1',
        timestamp: now - 1000,
        error: { kind: 'api_error', status: 500, message: 'Internal error' }
      }),
      buildExtractionRun({
        runId: 'failed-2',
        timestamp: now - 2000,
        error: { kind: 'parse_error', message: 'Missing tool call' }
      }),
      buildExtractionRun({
        runId: 'failed-3',
        timestamp: now - 3000,
        error: { kind: 'api_error', status: 529, message: 'Overloaded' }
      })
    ])

    const { app } = buildApp()
    const res = await request(app).get('/api/extractions/warnings')

    expect(res.status).toBe(200)
    expect(res.body.warnings).toEqual(expect.arrayContaining([
      expect.objectContaining({
        id: 'high_failure_rate',
        severity: 'critical',
        count: 3
      })
    ]))
  })

  it('does not emit stalled warnings for fresh installs or cold starts', async () => {
    const { app } = buildApp()

    mockedListExtractionRuns.mockReturnValueOnce([])
    const fresh = await request(app).get('/api/extractions/warnings')
    expect(fresh.status).toBe(200)
    expect(fresh.body.warnings.some((entry: { id: string }) => entry.id === 'stalled')).toBe(false)

    const now = Date.now()
    mockedListExtractionRuns.mockReturnValueOnce([
      buildExtractionRun({ runId: 'success-1', timestamp: now - 3 * DAY_MS, recordCount: 1, extractedRecordIds: ['record-1'] }),
      buildExtractionRun({ runId: 'success-2', timestamp: now - 2 * DAY_MS, recordCount: 1, extractedRecordIds: ['record-2'] }),
      buildExtractionRun({ runId: 'success-3', timestamp: now - DAY_MS, recordCount: 1, extractedRecordIds: ['record-3'] })
    ])
    const cold = await request(app).get('/api/extractions/warnings')
    expect(cold.status).toBe(200)
    expect(cold.body.warnings.some((entry: { id: string }) => entry.id === 'stalled')).toBe(false)
  })

  it('warns when successful extraction cadence is stalled', async () => {
    const now = Date.now()
    mockedListExtractionRuns.mockReturnValueOnce([
      buildExtractionRun({ runId: 'success-1', timestamp: now - 8 * DAY_MS, recordCount: 1, extractedRecordIds: ['record-1'] }),
      buildExtractionRun({ runId: 'success-2', timestamp: now - 7 * DAY_MS, recordCount: 1, extractedRecordIds: ['record-2'] }),
      buildExtractionRun({ runId: 'success-3', timestamp: now - 6 * DAY_MS, recordCount: 1, extractedRecordIds: ['record-3'] }),
      buildExtractionRun({ runId: 'success-4', timestamp: now - 5 * DAY_MS, recordCount: 1, extractedRecordIds: ['record-4'] })
    ])

    const { app } = buildApp()
    const res = await request(app).get('/api/extractions/warnings')

    expect(res.status).toBe(200)
    expect(res.body.warnings).toEqual(expect.arrayContaining([
      expect.objectContaining({
        id: 'stalled',
        severity: 'warning',
        latestRunId: 'success-4'
      })
    ]))
  })

  it('suppresses stalled warnings while extraction locks are active', async () => {
    const now = Date.now()
    mockedListExtractionRuns.mockReturnValueOnce([
      buildExtractionRun({ runId: 'success-1', timestamp: now - 8 * DAY_MS, recordCount: 1, extractedRecordIds: ['record-1'] }),
      buildExtractionRun({ runId: 'success-2', timestamp: now - 7 * DAY_MS, recordCount: 1, extractedRecordIds: ['record-2'] }),
      buildExtractionRun({ runId: 'success-3', timestamp: now - 6 * DAY_MS, recordCount: 1, extractedRecordIds: ['record-3'] }),
      buildExtractionRun({ runId: 'success-4', timestamp: now - 5 * DAY_MS, recordCount: 1, extractedRecordIds: ['record-4'] })
    ])
    mockedListInProgressExtractions.mockReturnValueOnce([
      { sessionId: 'session-active', pid: 123, startedAt: now - 1000, elapsedMs: 1000 }
    ])

    const { app } = buildApp()
    const res = await request(app).get('/api/extractions/warnings')

    expect(res.status).toBe(200)
    expect(res.body.summary).toMatchObject({
      inProgressCount: 1,
      inProgressLocksCollectionScoped: false,
      stalledSuppressedByInProgress: true
    })
    expect(res.body.warnings.some((entry: { id: string }) => entry.id === 'stalled')).toBe(false)
  })

  it('paginates extraction runs', async () => {
    mockedListExtractionRuns.mockReturnValueOnce([
      { runId: 'run-1', timestamp: 1 },
      { runId: 'run-2', timestamp: 2 },
      { runId: 'run-3', timestamp: 3 }
    ])

    const { app } = buildApp()
    const res = await request(app).get('/api/extractions?limit=1&offset=1')

    expect(res.status).toBe(200)
    expect(res.body.count).toBe(1)
    expect(res.body.total).toBe(3)
    expect(res.body.runs[0].runId).toBe('run-2')
  })

  it('honors collection override header for extraction reviews', async () => {
    mockedGetExtractionRun.mockReturnValueOnce({
      runId: 'run-1',
      sessionId: 'session-1',
      transcriptPath: '/tmp/session.jsonl',
      timestamp: 0,
      recordCount: 0,
      parseErrorCount: 0,
      extractedRecordIds: [],
      duration: 0
    })

    const { app } = buildApp()
    const res = await request(app)
      .post('/api/extractions/run-1/review')
      .set('X-LanceDB-Table', 'test-collection')
      .send({})

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('honors collection override header for extraction runs', async () => {
    mockedGetExtractionRun.mockReturnValueOnce({
      runId: 'run-1',
      extractedRecordIds: ['rec-1']
    })
    mockedFetchRecordsByIds.mockResolvedValueOnce([
      { id: 'rec-1', type: 'command' }
    ])

    const { app } = buildApp()
    const res = await request(app)
      .get('/api/extractions/run-1')
      .set('X-LanceDB-Table', 'test-collection')

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('returns ordered extraction records', async () => {
    mockedGetExtractionRun.mockReturnValueOnce({
      runId: 'run-1',
      extractedRecordIds: ['b', 'a']
    })
    mockedFetchRecordsByIds.mockResolvedValueOnce([
      { id: 'b', type: 'error' },
      { id: 'a', type: 'command' }
    ])

    const { app } = buildApp()
    const res = await request(app).get('/api/extractions/run-1')

    expect(res.status).toBe(200)
    expect(res.body.records.map((record: { id: string }) => record.id)).toEqual(['b', 'a'])
  })

  it('streams extraction reviews', async () => {
    mockedGetExtractionRun.mockReturnValueOnce({ runId: 'run-1' })
    mockedReviewExtractionStreaming.mockImplementationOnce(async (_runId, _config, onThinking) => {
      onThinking('reviewing')
      return { runId: 'run-1', status: 'ok' }
    })

    const { app } = buildApp()
    const res = await request(app)
      .post('/api/extractions/run-1/review?stream=true')
      .send({})

    expect(res.status).toBe(200)
    expect(res.headers['content-type']).toContain('text/event-stream')
    expect(res.text).toContain('data: {"thinking":"reviewing"}\n\n')
    expect(res.text).toContain('data: {"result":{"runId":"run-1","status":"ok"}}\n\n')
    expect(res.text).toContain('data: [DONE]\n\n')
  })

  it('deletes inserted and updated ID fields, not skipped storedRecordId mappings', async () => {
    mockedGetExtractionRun.mockReturnValueOnce({
      runId: 'run-1',
      sessionId: 'session-1',
      transcriptPath: '/tmp/session.jsonl',
      timestamp: 0,
      recordCount: 0,
      parseErrorCount: 0,
      skippedRecordCount: 1,
      failedRecordCount: 0,
      extractedRecordIds: ['inserted-owned'],
      updatedRecordIds: ['existing-updated'],
      extractedRecords: [{
        id: 'extracted-skipped',
        type: 'command',
        summary: 'Skipped duplicate',
        outcome: 'skipped',
        storedRecordId: 'existing-skipped'
      }],
      duration: 0
    })

    const { app } = buildApp()
    const res = await request(app).delete('/api/extractions/run-1')

    expect(res.status).toBe(200)
    expect(mockedDeleteRecordsByIds).toHaveBeenCalledWith(
      ['inserted-owned', 'existing-updated'],
      DEFAULT_CONFIG
    )
    expect(mockedDeleteRecordsByIds.mock.calls[0]?.[0]).not.toContain('existing-skipped')
    expect(mockedDeleteExtractionRun).toHaveBeenCalledWith('run-1', DEFAULT_CONFIG.lancedb.table)
  })
})

describe('maintenance routes', () => {
  it('rejects unknown review operations', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .post('/api/maintenance/unknown/review')
      .send({ result: { operation: 'unknown' } })

    expect(res.status).toBe(400)
    expect(res.body).toEqual({ error: 'Unknown operation' })
  })

  it('honors collection override header for maintenance reviews', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .post('/api/maintenance/promotion-suggestions/review')
      .set('X-LanceDB-Table', 'test-collection')
      .send({ result: { operation: 'promotion-suggestions', actions: [], candidates: [] } })

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('honors collection override header for maintenance run', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .post('/api/maintenance/run')
      .set('X-LanceDB-Table', 'test-collection')
      .send({ operation: 'cleanup' })

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('blocks execution for preview-only maintenance operations', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .post('/api/maintenance/run')
      .send({ operation: 'promotion-suggestions', dryRun: false })

    expect(res.status).toBe(403)
    expect(res.body).toEqual({ error: 'Operation is preview-only' })
    expect(mockedRunMaintenanceOperation).not.toHaveBeenCalled()
  })

  it('honors collection override header for maintenance run-all', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .post('/api/maintenance/run-all')
      .set('X-LanceDB-Table', 'test-collection')
      .send({ dryRun: true })

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('honors collection override header for maintenance stream', async () => {
    const { app } = buildApp()
    const res = await request(app)
      .get('/api/maintenance/stream')
      .set('X-LanceDB-Table', 'test-collection')

    expect(res.status).toBe(200)
    expect(mockedEnsureClient).toHaveBeenCalledTimes(1)
    expect(mockedEnsureClient.mock.calls[0]?.[0]).toMatchObject({
      lancedb: { table: 'test-collection' }
    })
  })

  it('streams maintenance reviews', async () => {
    mockedReviewMaintenanceResultStreaming.mockImplementationOnce(async (_result, _config, onThinking) => {
      onThinking('reviewing')
      return { status: 'ok' }
    })

    const { app } = buildApp()
    const res = await request(app)
      .post('/api/maintenance/promotion-suggestions/review?stream=true')
      .send({ result: { operation: 'promotion-suggestions', actions: [], candidates: [] } })

    expect(res.status).toBe(200)
    expect(res.headers['content-type']).toContain('text/event-stream')
    expect(res.text).toContain('data: {"thinking":"reviewing"}\n\n')
    expect(res.text).toContain('data: {"result":{"status":"ok"}}\n\n')
    expect(res.text).toContain('data: [DONE]\n\n')
  })

  it('streams maintenance run progress', async () => {
    mockedRunMaintenanceOperation.mockImplementation(async (operation, dryRun) => ({
      operation,
      dryRun,
      ok: true
    }))

    const { app } = buildApp()
    const res = await request(app).get('/api/maintenance/stream?dryRun=true')

    expect(res.status).toBe(200)
    expect(res.headers['content-type']).toContain('text/event-stream')
    expect(res.text).toContain('event: start')
    expect(res.text).toContain('event: progress')
    expect(res.text).toContain('event: result')
    expect(res.text).toContain('event: complete')
    expect(res.text).toContain('data: {"success":true,"runId":"')
  })

  it('validates suggestion apply payloads', async () => {
    const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'claude-memory-test-'))
    try {
      const { app } = buildApp({
        configRoot: tempRoot,
        suggestionAllowedRoots: [tempRoot]
      })
      const badPayload = await request(app).post('/api/maintenance/suggestions/apply').send([])
      expect(badPayload.status).toBe(400)
      expect(badPayload.body).toEqual({ error: 'Invalid payload' })

      const mismatch = await request(app).post('/api/maintenance/suggestions/apply').send({
        recordId: 'rec-1',
        action: 'new',
        targetFile: 'note.md',
        diff: buildNewFileDiff('other.md', ['hello'])
      })
      expect(mismatch.status).toBe(400)
      expect(mismatch.body).toEqual({ error: 'Diff target does not match targetFile' })

      const traversal = await request(app).post('/api/maintenance/suggestions/apply').send({
        recordId: 'rec-1',
        action: 'new',
        targetFile: '../hack.md',
        diff: buildNewFileDiff('../hack.md', ['hello'])
      })
      expect(traversal.status).toBe(400)
      expect(traversal.body).toEqual({ error: 'Invalid targetFile path' })

      const nonMarkdown = await request(app).post('/api/maintenance/suggestions/apply').send({
        recordId: 'rec-1',
        action: 'new',
        targetFile: 'package.json',
        diff: buildNewFileDiff('package.json', ['{}'])
      })
      expect(nonMarkdown.status).toBe(400)
      expect(nonMarkdown.body.error).toContain('markdown (.md)')

      const forbiddenDir = await request(app).post('/api/maintenance/suggestions/apply').send({
        recordId: 'rec-1',
        action: 'new',
        targetFile: 'src/hack.md',
        diff: buildNewFileDiff('src/hack.md', ['# nope'])
      })
      expect(forbiddenDir.status).toBe(400)
      expect(forbiddenDir.body.error).toContain('markdown (.md)')
    } finally {
      await fs.rm(tempRoot, { recursive: true, force: true })
    }
  })

  it('applies new and edit suggestions', async () => {
    const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'claude-memory-test-'))
    try {
      const { app } = buildApp({
        configRoot: tempRoot,
        suggestionAllowedRoots: [tempRoot]
      })

      const newTarget = 'notes/new.md'
      const newDiff = buildNewFileDiff(newTarget, ['line one', 'line two'])
      const createRes = await request(app).post('/api/maintenance/suggestions/apply').send({
        recordId: 'rec-1',
        action: 'new',
        targetFile: newTarget,
        diff: newDiff
      })

      expect(createRes.status).toBe(200)
      expect(createRes.body.success).toBe(true)
      const createdContent = await fs.readFile(path.join(tempRoot, newTarget), 'utf-8')
      expect(createdContent).toBe('line one\nline two\n')

      const existingTarget = 'existing.md'
      await fs.writeFile(path.join(tempRoot, existingTarget), 'base\n', 'utf-8')
      const editDiff = buildEditDiff(existingTarget, ['base'], ['appended'])
      const editRes = await request(app).post('/api/maintenance/suggestions/apply').send({
        recordId: 'rec-2',
        action: 'edit',
        targetFile: existingTarget,
        diff: editDiff
      })

      expect(editRes.status).toBe(200)
      const updatedContent = await fs.readFile(path.join(tempRoot, existingTarget), 'utf-8')
      expect(updatedContent).toBe('base\nappended\n')
    } finally {
      await fs.rm(tempRoot, { recursive: true, force: true })
    }
  })

  it('returns conflict for existing targets without overwrite', async () => {
    const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'claude-memory-test-'))
    try {
      const { app } = buildApp({
        configRoot: tempRoot,
        suggestionAllowedRoots: [tempRoot]
      })

      const target = 'exists.md'
      await fs.writeFile(path.join(tempRoot, target), 'base\n', 'utf-8')
      const diff = buildNewFileDiff(target, ['line'])
      const res = await request(app).post('/api/maintenance/suggestions/apply').send({
        recordId: 'rec-1',
        action: 'new',
        targetFile: target,
        diff
      })

      expect(res.status).toBe(409)
      expect(res.body).toEqual({ error: 'Target file already exists' })
    } finally {
      await fs.rm(tempRoot, { recursive: true, force: true })
    }
  })

  it('rejects invalid diff formats', async () => {
    const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'claude-memory-test-'))
    try {
      const { app } = buildApp({
        configRoot: tempRoot,
        suggestionAllowedRoots: [tempRoot]
      })

      const invalidDiff = [
        'diff --git a/file.md b/file.md',
        '--- a/file.md',
        '+++ b/file.md',
        '@@ -1,1 +1,1 @@',
        ' unchanged line'
      ].join('\n')

      const res = await request(app).post('/api/maintenance/suggestions/apply').send({
        recordId: 'rec-1',
        action: 'edit',
        targetFile: 'file.md',
        diff: invalidDiff
      })

      expect(res.status).toBe(400)
      expect(res.body).toEqual({ error: 'Invalid diff format' })
    } finally {
      await fs.rm(tempRoot, { recursive: true, force: true })
    }
  })

  it('rejects stale edit diffs when hunk context mismatches', async () => {
    const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'claude-memory-test-'))
    try {
      const { app } = buildApp({
        configRoot: tempRoot,
        suggestionAllowedRoots: [tempRoot]
      })

      const target = 'stale.md'
      await fs.writeFile(path.join(tempRoot, target), 'current line\n', 'utf-8')
      const staleDiff = [
        `diff --git a/${target} b/${target}`,
        `--- a/${target}`,
        `+++ b/${target}`,
        '@@ -1,1 +1,2 @@',
        ' expected line',
        '+appended line'
      ].join('\n')

      const res = await request(app).post('/api/maintenance/suggestions/apply').send({
        recordId: 'rec-1',
        action: 'edit',
        targetFile: target,
        diff: staleDiff
      })

      expect(res.status).toBe(409)
      expect(res.body.error).toContain('context mismatch')
      const content = await fs.readFile(path.join(tempRoot, target), 'utf-8')
      expect(content).toBe('current line\n')
    } finally {
      await fs.rm(tempRoot, { recursive: true, force: true })
    }
  })

  it('rejects invalid X-LanceDB-Table headers across dashboard routes', async () => {
    const { app } = buildApp()
    for (const badTable of ['.', '..', '../evil', 'a/b', 'table name']) {
      const res = await request(app)
        .post('/api/reset-collection')
        .set('X-LanceDB-Table', badTable)
      expect(res.status).toBe(400)
    }
    expect(mockedResetCollection).not.toHaveBeenCalled()
  })

  it('restores deprecated memories via POST /api/memories/:id/restore', async () => {
    const { app } = buildApp()
    mockedGetRecord
      .mockResolvedValueOnce({
        id: 'dep-1',
        type: 'discovery',
        what: 'fact',
        where: 'src/a.ts',
        evidence: 'ev',
        confidence: 'verified',
        deprecated: true
      } as never)
      .mockResolvedValueOnce({
        id: 'dep-1',
        type: 'discovery',
        what: 'fact',
        where: 'src/a.ts',
        evidence: 'ev',
        confidence: 'verified',
        deprecated: false
      } as never)
    mockedPatchRecordsByIds.mockResolvedValueOnce(1)

    const res = await request(app).post('/api/memories/dep-1/restore')
    expect(res.status).toBe(200)
    expect(mockedPatchRecordsByIds).toHaveBeenCalledWith(
      ['dep-1'],
      {
        deprecated: false,
        deprecatedAt: null,
        deprecatedReason: null,
        supersedingRecordId: null
      },
      expect.anything()
    )
    expect(res.body.success).toBe(true)
    expect(res.body.record.deprecated).toBe(false)
  })

  it('blocks dangling symlink escape on POST /api/maintenance/suggestions/apply even with overwrite=true', async () => {
    const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'claude-memory-dangling-root-'))
    const outsideDir = await fs.mkdtemp(path.join(os.tmpdir(), 'claude-memory-dangling-outside-'))
    const outsideTarget = path.join(outsideDir, 'pwned.sh')
    try {
      await fs.symlink(outsideTarget, path.join(tempRoot, 'link.md'))
      const { app } = buildApp({
        configRoot: tempRoot,
        suggestionAllowedRoots: [tempRoot]
      })

      const res = await request(app).post('/api/maintenance/suggestions/apply').send({
        recordId: 'rec-evil',
        action: 'new',
        targetFile: 'link.md',
        overwrite: true,
        diff: buildNewFileDiff('link.md', ['#!/bin/sh', 'echo pwned'])
      })

      expect(res.status).toBe(400)
      expect(nodeFs.existsSync(outsideTarget)).toBe(false)
    } finally {
      await fs.rm(tempRoot, { recursive: true, force: true })
      await fs.rm(outsideDir, { recursive: true, force: true })
    }
  })

  it('rejects preview-only operations with 403 on GET /api/maintenance/stream?dryRun=false', async () => {
    const { app } = buildApp()
    const res = await request(app).get('/api/maintenance/stream?dryRun=false&operation=promotion-suggestions')
    expect(res.status).toBe(403)
    expect(res.body).toEqual({ error: 'Operation is preview-only' })
    expect(mockedRunMaintenanceOperation).not.toHaveBeenCalled()
  })

  it('canonicalizes symlinked project paths in GET /api/memories and POST /api/memories', async () => {
    const tempBase = await fs.mkdtemp(path.join(os.tmpdir(), 'claude-memory-symlink-proj-'))
    const realProj = path.join(tempBase, 'real-proj')
    const linkProj = path.join(tempBase, 'link-proj')
    try {
      await fs.mkdir(realProj, { recursive: true })
      await fs.symlink(realProj, linkProj)
      const canonicalRealProj = nodeFs.realpathSync(realProj)
      const { app } = buildApp()

      mockedQueryRecords.mockResolvedValueOnce([])
      mockedCountRecords.mockResolvedValueOnce(0)
      const listRes = await request(app).get('/api/memories').query({ project: linkProj })
      expect(listRes.status).toBe(200)
      expect(mockedQueryRecords).toHaveBeenCalledWith(
        expect.objectContaining({
          filter: expect.stringContaining(`project = '${canonicalRealProj}'`)
        }),
        expect.anything()
      )

      mockedInsertRecord.mockResolvedValueOnce(undefined)
      const postRes = await request(app).post('/api/memories').send({
        type: 'command',
        command: 'pnpm test',
        exitCode: 0,
        outcome: 'success',
        project: linkProj,
        sourceExcerpt: 'ran tests',
        context: { project: linkProj, cwd: linkProj, intent: 'run tests' }
      })
      expect(postRes.status).toBe(201)
      const inserted = mockedInsertRecord.mock.calls[0][0] as any
      expect(inserted.project).toBe(canonicalRealProj)
      expect(inserted.context.project).toBe(canonicalRealProj)
      expect(inserted.context.cwd).toBe(canonicalRealProj)
    } finally {
      await fs.rm(tempBase, { recursive: true, force: true })
    }
  })
})

afterAll(() => {
  nodeFs.rmSync(testStorageRoot, { recursive: true, force: true })
})
