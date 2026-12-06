import { describe, expect, it, vi } from 'vitest'
import {
  CONTEXT_PREAMBLE,
  DEFAULT_MAINTENANCE_SETTINGS,
  DEFAULT_RETRIEVAL_SETTINGS,
  GLOBAL_STATS_PROJECT_LABEL,
  SERVER_CONTEXT_PREAMBLE,
  SERVER_USER_EDITABLE_SETTING_KEYS,
  buildContextPreamble,
  buildExtractionSystemPrompt,
  createMemoryStatsAccumulator,
  extractGitRemoteSlug,
  filterServerUserEditableSettings,
  formatPortableProjectLabel,
  formatRecordForTool,
  formatSearchResultForTool,
  isCatchAllDirectory,
  isServerUserEditableSettingKey,
  lookupFailureMemoriesCore,
  normalizePortableProject,
  parseRecordFromRow,
  retrieveContextCore,
  reverseToolNameForRequest,
  reverseToolNameTransform,
  transformOutboundOAuthToolsBody,
  transformSseEventToolNames,
  transformToolNameForOAuth,
  type DiscoveryRecord,
  type EmbeddingClient,
  type MemoryBm25Store,
  type MemoryRetrievalStore,
  type ProcedureRecord,
  type SessionSuppressionStore
} from '../src/index.js'

describe('shared @claude-memory/core exports', () => {
  it('round-trips OAuth tool names across outbound requests and SSE responses', () => {
    expect(transformToolNameForOAuth('search_memories')).toBe('Search_memories')
    expect(transformToolNameForOAuth('mcp__claude-memory__search_memories')).toBe('mcp__claude-memory__search_memories')
    expect(transformToolNameForOAuth('Bash')).toBe('Bash')
    expect(reverseToolNameTransform('Search_memories')).toBe('search_memories')
    expect(reverseToolNameTransform('mcp__claude-memory__search_memories')).toBe('mcp__claude-memory__search_memories')

    const body: Record<string, unknown> = {
      tools: [{ name: 'search_memories' }, { name: 'Bash' }],
      tool_choice: { type: 'tool', name: 'search_memories' },
      messages: [{
        role: 'assistant',
        content: [{ type: 'tool_use', name: 'search_memories', input: {} }]
      }]
    }
    const renamed = new Map<string, string>()
    const result = transformOutboundOAuthToolsBody(body, renamed)
    expect(result).toEqual({ modified: true, trackedRequestTools: true })
    expect(renamed.get('Search_memories')).toBe('search_memories')
    expect(renamed.has('Bash')).toBe(false)
    expect(body.tools).toEqual([{ name: 'Search_memories' }, { name: 'Bash' }])
    expect(body.tool_choice).toEqual({ type: 'tool', name: 'Search_memories' })
    expect(reverseToolNameForRequest('Search_memories', renamed, result.trackedRequestTools)).toBe('search_memories')
    expect(reverseToolNameForRequest('Bash', renamed, result.trackedRequestTools)).toBe('Bash')

    const sseLine = 'data: {"type":"content_block_start","content_block":{"type":"tool_use","name":"Search_memories"}}'
    const restored = transformSseEventToolNames(sseLine, renamed, result.trackedRequestTools)
    expect(restored).toContain('"name":"search_memories"')
  })

  it('normalizes portable project attribution and catch-all directories', () => {
    expect(isCatchAllDirectory('/home/alice')).toBe(true)
    expect(isCatchAllDirectory('/Users/alice/Downloads')).toBe(true)
    expect(isCatchAllDirectory('/tmp/scratch')).toBe(true)
    expect(isCatchAllDirectory('/mnt')).toBe(true)
    expect(isCatchAllDirectory('/mnt/Programming')).toBe(true)
    expect(isCatchAllDirectory('/mnt/programming')).toBe(true)
    expect(isCatchAllDirectory('/home/alice/Programming')).toBe(true)
    expect(isCatchAllDirectory('~/Projects')).toBe(true)
    expect(isCatchAllDirectory('~/projects')).toBe(true)
    expect(isCatchAllDirectory('/root/Projects')).toBe(true)
    expect(isCatchAllDirectory('/home/alice/tmp')).toBe(true)
    expect(isCatchAllDirectory('/home/alice/code/claude-memory')).toBe(false)
    expect(isCatchAllDirectory('/mnt/Programming/ai-proxy')).toBe(false)
    expect(isCatchAllDirectory('/home/alice/tmp/borg-wt-fix')).toBe(false)

    expect(extractGitRemoteSlug('git@github.com:Org/Claude-Memory.git')).toBe('git:github.com/Org/Claude-Memory')
    expect(extractGitRemoteSlug('https://github.com/Org/Claude-Memory.git')).toBe('git:github.com/Org/Claude-Memory')

    expect(normalizePortableProject('/home/alice/code/claude-memory')).toEqual({
      scope: 'project',
      project: 'repo:claude-memory',
      cwd: '/home/alice/code/claude-memory'
    })
    expect(normalizePortableProject('/mnt/Programming/claude-memory-worktree-drop-legacy')).toEqual({
      scope: 'project',
      project: 'repo:claude-memory',
      cwd: '/mnt/Programming/claude-memory-worktree-drop-legacy'
    })
    expect(normalizePortableProject('/mnt/Programming/claude-memory-worktree')).toEqual({
      scope: 'project',
      project: 'repo:claude-memory',
      cwd: '/mnt/Programming/claude-memory-worktree'
    })
    expect(normalizePortableProject('/home/luth/tmp/borg-wt-fix-cpu')).toEqual({
      scope: 'project',
      project: 'repo:borg',
      cwd: '/home/luth/tmp/borg-wt-fix-cpu'
    })
    expect(normalizePortableProject('/mnt/Programming/worktree-tools')).toEqual({
      scope: 'project',
      project: 'repo:worktree-tools',
      cwd: '/mnt/Programming/worktree-tools'
    })
    expect(normalizePortableProject('/mnt/Programming/git-worktree-tools')).toEqual({
      scope: 'project',
      project: 'repo:git-worktree-tools',
      cwd: '/mnt/Programming/git-worktree-tools'
    })
    expect(normalizePortableProject('/mnt/Programming/foo-worktree-bar', {
      text: 'origin https://github.com/org/foo-worktree-bar.git'
    })).toEqual({
      scope: 'project',
      project: 'repo:foo-worktree-bar',
      cwd: '/mnt/Programming/foo-worktree-bar',
      remoteSlug: 'git:github.com/org/foo-worktree-bar'
    })
    expect(normalizePortableProject('repo:claude-memory-worktree-drop-legacy')).toEqual({
      scope: 'project',
      project: 'repo:claude-memory'
    })
    expect(normalizePortableProject('/mnt/Programming')).toEqual({
      scope: 'environment',
      project: '',
      cwd: '/mnt/Programming'
    })
    expect(formatPortableProjectLabel('/mnt/Programming/claude-memory-worktree-drop-legacy')).toBe('claude-memory')
    expect(formatPortableProjectLabel('repo:claude-memory-worktree-drop-legacy')).toBe('claude-memory')
    expect(normalizePortableProject('/home/alice/code/claude-memory', {
      text: 'origin https://github.com/Org/Repo.git'
    })).toEqual({
      scope: 'project',
      project: 'repo:claude-memory',
      cwd: '/home/alice/code/claude-memory',
      remoteSlug: 'git:github.com/Org/Repo'
    })
    expect(normalizePortableProject('/home/alice/Downloads')).toEqual({
      scope: 'environment',
      project: '',
      cwd: '/home/alice/Downloads'
    })
    expect(formatPortableProjectLabel('repo:claude-memory')).toBe('claude-memory')
    expect(formatPortableProjectLabel('git:github.com/Org/Repo')).toBe('Org/Repo')
  })

  it('enforces SERVER_USER_EDITABLE_SETTING_KEYS allowlist for server user settings', () => {
    expect(SERVER_USER_EDITABLE_SETTING_KEYS.has('minSemanticSimilarity')).toBe(true)
    expect(isServerUserEditableSettingKey('mmrLambda')).toBe(true)

    const disallowed = [
      'extractionModel',
      'reviewModel',
      'chatModel',
      'enableHaikuRetrieval',
      'maxTranscriptChars',
      'prePromptTimeoutMs',
      'stage2RerankTimeoutMs',
      'stage2TopK',
      'haikuQueryTimeoutMs',
      'haikuExpansionCount',
      'maintenanceIntervalHours',
      'autoRebuildEnabled',
      'enableEntityKeywords',
      'enableRelationExpansion',
      'maxRelationHops',
      'maxRelationExpansions',
      'relationHopDecay',
      'enableEntityEdges',
      'minExpandedScore',
      'unknownKey'
    ]
    for (const key of disallowed) {
      expect(isServerUserEditableSettingKey(key)).toBe(false)
    }

    const filtered = filterServerUserEditableSettings({
      minSemanticSimilarity: 0.45,
      mmrLambda: 0.65,
      suppressionMode: 'hard',
      extractionModel: 'claude-opus-4-6',
      enableHaikuRetrieval: true,
      enableEntityKeywords: true,
      enableRelationExpansion: true,
      maxRelationHops: 2,
      enableEntityEdges: true,
      minExpandedScore: 0.5,
      prePromptTimeoutMs: 999999,
      maxTranscriptChars: 5000000
    })

    expect(filtered.allowed).toEqual({
      minSemanticSimilarity: 0.45,
      mmrLambda: 0.65,
      suppressionMode: 'hard'
    })
    expect(filtered.errors).toEqual({})
    expect(filtered.rejectedKeys.sort()).toEqual([
      'enableEntityEdges',
      'enableEntityKeywords',
      'enableHaikuRetrieval',
      'enableRelationExpansion',
      'extractionModel',
      'maxRelationHops',
      'maxTranscriptChars',
      'minExpandedScore',
      'prePromptTimeoutMs'
    ])
  })

  it('projects curated MCP tool records via formatRecordForTool and formatSearchResultForTool without sourceExcerpt or embeddings', () => {
    const discovery: DiscoveryRecord = {
      id: 'rec-tool-1',
      type: 'discovery',
      what: 'SQLite uses WAL mode',
      where: 'packages/proxy-server/src/db.ts',
      evidence: 'PRAGMA journal_mode=WAL',
      confidence: 'verified',
      scope: 'project',
      project: 'repo:claude-memory',
      timestamp: 1_700_000_000_000,
      deprecated: false,
      volatility: 'stable',
      sourceSessionId: 'sess-secret',
      sourceExcerpt: 'MULTI_KB_TRANSCRIPT_EXCERPT_THAT_MUST_NOT_LEAK',
      embedding: [0.1, 0.2, 0.3],
      retrievalCount: 99,
      usageCount: 42
    }

    const projected = formatRecordForTool(discovery)
    expect(projected).toMatchObject({
      id: 'rec-tool-1',
      type: 'discovery',
      scope: 'project',
      project: 'repo:claude-memory',
      timestamp: new Date(1_700_000_000_000).toISOString(),
      deprecated: false,
      volatility: 'stable',
      what: 'SQLite uses WAL mode',
      where: 'packages/proxy-server/src/db.ts',
      evidence: 'PRAGMA journal_mode=WAL',
      confidence: 'verified'
    })
    expect(typeof projected.snippet).toBe('string')
    expect(projected.sourceExcerpt).toBeUndefined()
    expect(projected.sourceSessionId).toBeUndefined()
    expect(projected.embedding).toBeUndefined()
    expect(projected.retrievalCount).toBeUndefined()

    const proc: ProcedureRecord = {
      id: 'proc-tool-1',
      type: 'procedure',
      name: 'Restart sidecar',
      steps: ['systemctl restart ai-proxy-memory'],
      context: { project: 'repo:claude-memory' },
      scope: 'project',
      project: 'repo:claude-memory',
      timestamp: 1_700_000_000_000,
      sourceExcerpt: 'SHOULD_BE_OMITTED',
      embedding: [1, 0]
    }
    const projectedProc = formatRecordForTool(proc)
    expect(projectedProc.context).toEqual({ project: 'repo:claude-memory' })
    expect(projectedProc.sourceExcerpt).toBeUndefined()
    expect(projectedProc.embedding).toBeUndefined()

    const searchHit = formatSearchResultForTool({
      record: discovery,
      similarity: 0.87654,
      score: 0.91234,
      keywordMatch: true
    })
    expect(searchHit.similarity).toBe(0.877)
    expect(searchHit.score).toBe(0.912)
    expect(searchHit.keywordMatch).toBe(true)
    expect(searchHit.sourceExcerpt).toBeUndefined()
    expect(searchHit.embedding).toBeUndefined()
  })

  it('preserves top-level volatility and ttl_days columns in parseRecordFromRow', () => {
    const parsed = parseRecordFromRow({
      id: 'rec-vol-1',
      type: 'discovery',
      content: JSON.stringify({
        id: 'rec-vol-1',
        type: 'discovery',
        what: 'Evolving detail',
        where: 'src/config.ts',
        evidence: 'observed during test',
        confidence: 'verified',
        scope: 'project',
        project: 'repo:demo',
        timestamp: 1_700_000_000_000
      }),
      project: 'repo:demo',
      scope: 'project',
      timestamp: 1_700_000_000_000,
      volatility: 'ephemeral',
      ttl_days: 14
    })

    expect(parsed).not.toBeNull()
    expect(parsed?.volatility).toBe('ephemeral')
    expect(parsed?.ttlDays).toBe(14)
  })

  it('defaults buildExtractionSystemPrompt to omit local CLAUDE.md/AGENTS.md/memory_write guidance and uses persona-neutral admission rules', () => {
    const serverPrompt = buildExtractionSystemPrompt()
    expect(serverPrompt).not.toContain('CLAUDE.md')
    expect(serverPrompt).not.toContain('AGENTS.md')
    expect(serverPrompt).not.toContain('memory_write')
    expect(serverPrompt).not.toContain('coding assistant transcripts')
    expect(serverPrompt).toContain('Admission test (CRITICAL)')
    expect(serverPrompt).toContain('Zero records is the normal result for most windows.')
    expect(serverPrompt).toContain('Drop candidates tied to ad-hoc operational sweeps')
    expect(serverPrompt).not.toContain('"ephemeral":')
    expect(DEFAULT_MAINTENANCE_SETTINGS.lowUsageHighRetrievalMin).toBe(10)

    const localPrompt = buildExtractionSystemPrompt({
      includeStaticDocsGuidance: true,
      includeWriteHintsGuidance: true
    })
    expect(localPrompt).toContain('CLAUDE.md')
    expect(localPrompt).toContain('AGENTS.md')
    expect(localPrompt).toContain('memory_write')
  })

  it('builds tool-name-specific context preambles', () => {
    expect(CONTEXT_PREAMBLE).toContain('mcp__claude-memory__search_memories')
    expect(SERVER_CONTEXT_PREAMBLE).toContain('search_memories')
    expect(SERVER_CONTEXT_PREAMBLE).not.toContain('mcp__claude-memory__')
    expect(buildContextPreamble('custom_search')).toContain('custom_search')
  })

  it('aggregates memory stats averaging strictly over active records with retrievalCount > 0', () => {
    const acc = createMemoryStatsAccumulator()
    acc.add({
      id: 'd1',
      type: 'discovery',
      what: 'fact',
      where: 'a.ts',
      evidence: 'ok',
      confidence: 'verified',
      scope: 'global',
      project: '',
      timestamp: 1,
      deprecated: false,
      retrievalCount: 10,
      usageCount: 5
    })
    acc.add({
      id: 'c1',
      type: 'command',
      command: 'pnpm test',
      exitCode: 0,
      outcome: 'success',
      context: { project: 'repo:demo' },
      scope: 'project',
      project: 'repo:demo',
      timestamp: 2,
      deprecated: false,
      retrievalCount: 0,
      usageCount: 0
    })
    acc.add({
      id: 'w1',
      type: 'warning',
      avoid: 'bad',
      useInstead: 'good',
      reason: 'why',
      severity: 'medium',
      scope: 'global',
      project: '',
      timestamp: 3,
      deprecated: true,
      retrievalCount: 10,
      usageCount: 10
    })

    const summary = acc.finish()
    expect(summary.total).toBe(2)
    expect(summary.active).toBe(2)
    expect(summary.totalAll).toBe(3)
    expect(summary.deprecated).toBe(1)
    expect(summary.byProject[GLOBAL_STATS_PROJECT_LABEL]).toBe(1)
    expect(summary.byProject['repo:demo']).toBe(1)
    // Only the single active retrieved record (5/10 = 0.5) contributes to averages
    expect(summary.avgRetrievalCount).toBe(10)
    expect(summary.avgUsageCount).toBe(5)
    expect(summary.avgUsageRatio).toBeCloseTo(0.5, 5)
  })

  it('aborts retrieveContextCore cleanly via AbortSignal and honors expired deadlineMs without session writes', async () => {
    const controller = new AbortController()
    let promptStateWrites = 0
    let retrievalStateWrites = 0

    const store: MemoryRetrievalStore = {
      hybridSearch: async (params) => {
        if (params.signal?.aborted) throw new Error('aborted')
        return []
      }
    }
    const embedder: EmbeddingClient = {
      dimensions: 2,
      embed: async (_texts, opts) => {
        controller.abort()
        if (opts?.signal?.aborted) {
          throw new Error('aborted during embed')
        }
        return [[1, 0]]
      }
    }
    const sessionStore: SessionSuppressionStore = {
      load: async () => ({
        sessionId: 's1',
        createdAt: 1,
        lastActivity: 1,
        memories: [],
        recentlyInjectedIds: ['m1'],
        previousPromptEmbedding: [0, 1],
        retrievalStateVersion: 1
      }),
      updatePromptStateIfVersion: async () => {
        promptStateWrites += 1
        return null
      },
      updateRetrievalState: async () => {
        retrievalStateWrites += 1
        return null
      }
    }

    const abortedResult = await retrieveContextCore(
      {
        prompt: 'test abort handling in retrieval pipeline',
        cwd: '/workspace/demo',
        project: 'repo:demo',
        signals: { commands: [], errors: [] },
        settings: DEFAULT_RETRIEVAL_SETTINGS,
        injectionConfig: { maxRecords: 5, maxChars: 2000, format: 'markdown' },
        sessionId: 's1',
        signal: controller.signal,
        deadlineMs: Date.now() + 500
      },
      { store, embedder, sessionStore }
    )

    expect(abortedResult.timedOut).toBe(false)
    expect(abortedResult.context).toBeNull()
    expect(abortedResult.results).toEqual([])
    expect(promptStateWrites).toBe(0)
    expect(retrievalStateWrites).toBe(0)

    const expiredResult = await retrieveContextCore(
      {
        prompt: 'test expired deadline handling',
        cwd: '/workspace/demo',
        project: 'repo:demo',
        signals: { commands: [], errors: [] },
        settings: DEFAULT_RETRIEVAL_SETTINGS,
        injectionConfig: { maxRecords: 5, maxChars: 2000, format: 'markdown' },
        sessionId: 's1',
        deadlineMs: Date.now() - 10
      },
      { store, embedder, sessionStore }
    )

    expect(expiredResult.timedOut).toBe(true)
    expect(expiredResult.context).toBeNull()
    expect(expiredResult.results).toEqual([])
    expect(promptStateWrites).toBe(0)
  })

  it('short-circuits lookupFailureMemoriesCore when signal is already aborted', async () => {
    const controller = new AbortController()
    controller.abort()

    let bm25Calls = 0
    const store: MemoryBm25Store = {
      bm25Search: async () => {
        bm25Calls += 1
        return [{
          record: {
            id: 'r1',
            type: 'error',
            errorText: 'ENOENT',
            resolution: 'create dir',
            project: 'repo:demo',
            scope: 'project',
            timestamp: 1
          } as unknown as DiscoveryRecord,
          score: 5,
          similarity: 0,
          keywordMatch: true,
          bm25Score: 5
        }]
      }
    }

    const result = await lookupFailureMemoriesCore(
      {
        payload: { tool_name: 'Bash', error: 'ENOENT: no such file or directory' },
        project: 'repo:demo',
        signal: controller.signal
      },
      store
    )

    expect(bm25Calls).toBe(0)
    expect(result.matches).toEqual([])
    expect(result.context).toBeNull()
  })
})
