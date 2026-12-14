import { describe, expect, it, vi } from 'vitest'
import {
  buildExtractionSystemPrompt,
  coerceExtractionResult,
  extractRecordsCore,
  extractRepoProjectCandidates,
  resolveRepoProjectFromPath,
  type ExtractionContext,
  type LlmCompletionRequest,
  type LlmTransport
} from '../src/index.js'
import { EMIT_RECORDS_TOOL, buildUserPrompt } from '../src/extract.js'

const SESSION_PROJECT = 'repo:claude-memory'
const OTHER_PROJECT = 'repo:kira-runtime'
const ALLOWED_PROJECTS = [SESSION_PROJECT, OTHER_PROJECT, 'repo:mic_atlas']

function discovery(extra: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    type: 'discovery',
    what: 'Kira runtime keeps its state under ~/.local/state/kira-runtime',
    where: '~/.local/state/kira-runtime',
    evidence: 'ls ~/.local/state/kira-runtime',
    confidence: 'verified',
    sourceExcerpt: 'ls ~/.local/state/kira-runtime',
    ...extra
  }
}

function repoContext(overrides: Partial<ExtractionContext> = {}): ExtractionContext {
  return {
    sessionId: 's-attr',
    cwd: '/mnt/Programming/claude-memory',
    project: SESSION_PROJECT,
    allowedProjects: ALLOWED_PROJECTS,
    ...overrides
  }
}

function catchAllContext(overrides: Partial<ExtractionContext> = {}): ExtractionContext {
  return { sessionId: 's-home', cwd: '/home/luthriel', allowedProjects: ALLOWED_PROJECTS, ...overrides }
}

describe('extractRepoProjectCandidates', () => {
  it('derives repos from every workspace-root path form, in order of first appearance', () => {
    const text = [
      'cat /Users/alice/Repos/zeta/README.md',
      'cd /mnt/Programming/claude-memory/packages/core && pnpm test',
      'vim ~/Programming/kira-runtime/src/main.ts',
      'ls /home/bob/Projects/alpha/src',
      'ls /root/Workspaces/beta'
    ].join('\n')
    expect(extractRepoProjectCandidates(text)).toEqual([
      'repo:zeta',
      'repo:claude-memory',
      'repo:kira-runtime',
      'repo:alpha',
      'repo:beta'
    ])
  })

  it('maps worktrees to their repo and ignores catch-all, dot, and swarm worktree directories', () => {
    const text = [
      '/mnt/Programming/claude-memory/.claude/worktrees/feature-x/src/a.ts',
      '/mnt/Programming/claude-memory-wt-hotfix/src/b.ts',
      '/home/luthriel/Programming/dots-worktree-refactor/zshrc',
      'ls /mnt/Programming',
      'ls ~/Programming/',
      '/mnt/Programming/.cache/thing',
      '/mnt/Programming/codex-swarm-worktrees/abc123/src/c.ts',
      'not-a-root/mnt/Programming/nested/x'
    ].join('\n')
    expect(extractRepoProjectCandidates(text)).toEqual(['repo:claude-memory', 'repo:dots'])
  })

  it('matches explicit known-project mentions on word boundaries and skips tiny names', () => {
    const knownProjects = ['repo:ai', 'repo:dots', 'repo:kira-runtime', 'repo:claude-memory', 'repo:mic_atlas']
    expect(
      extractRepoProjectCandidates(
        'Why does repo:kira-runtime differ from mic_atlas? Ask the ai about dots. Not claude-memory.ts or claude-memory-wt.',
        { knownProjects }
      )
    ).toEqual(['repo:kira-runtime', 'repo:mic_atlas', 'repo:dots'])
    expect(extractRepoProjectCandidates('state lives in ~/.local/state/kira-runtime/', { knownProjects }))
      .toEqual(['repo:kira-runtime'])
    expect(extractRepoProjectCandidates('KIRA-RUNTIME logs', { knownProjects })).toEqual(['repo:kira-runtime'])
    expect(extractRepoProjectCandidates('nothing relevant here', { knownProjects })).toEqual([])
  })

  it('ignores workspace-root files but keeps dotted repo directories', () => {
    expect(extractRepoProjectCandidates('cat /mnt/Programming/CLAUDE.md ~/Programming/notes.txt')).toEqual([])
    expect(extractRepoProjectCandidates('ls /mnt/Programming/next.js/ /mnt/Programming/socket.io/src')).toEqual([
      'repo:next.js',
      'repo:socket.io'
    ])
  })

  it('restricts path candidates to known projects in canonical casing when knownProjects is given', () => {
    const text = 'repo:alpha then /mnt/Programming/Alpha/x then /mnt/Programming/beta/y'
    expect(extractRepoProjectCandidates(text)).toEqual(['repo:Alpha', 'repo:beta'])
    expect(extractRepoProjectCandidates(text, { knownProjects: ['repo:alpha'] })).toEqual(['repo:alpha'])
    expect(extractRepoProjectCandidates('edit /mnt/Programming/CLAUDE.md', { knownProjects: ['repo:claude-memory'] })).toEqual([])
  })

  it('caps the candidate list deterministically', () => {

    const many = Array.from({ length: 20 }, (_, i) => `/mnt/Programming/repo${String(i).padStart(2, '0')}/f`).join(' ')
    const capped = extractRepoProjectCandidates(many)
    expect(capped).toHaveLength(16)
    expect(capped[0]).toBe('repo:repo00')
    expect(capped[15]).toBe('repo:repo15')
    expect(extractRepoProjectCandidates(many, { limit: 2 })).toEqual(['repo:repo00', 'repo:repo01'])
  })

  it('resolves slugs and paths to canonical repo projects', () => {
    expect(resolveRepoProjectFromPath('repo:claude-memory-wt-fix')).toBe('repo:claude-memory')
    expect(resolveRepoProjectFromPath('git:github.com/acme/widget')).toBe('repo:widget')
    expect(resolveRepoProjectFromPath('~/.local/state/kira-runtime')).toBe('repo:kira-runtime')
    expect(resolveRepoProjectFromPath('/mnt/Programming')).toBeNull()
    expect(resolveRepoProjectFromPath('/home/luthriel')).toBeNull()
  })
})

describe('explicit project attribution against the closed allowlist', () => {
  it('assigns an allowlisted non-session project from bare names, repo slugs, and paths (case-insensitive)', () => {
    for (const requested of ['kira-runtime', 'repo:Kira-Runtime', '/mnt/Programming/kira-runtime/src/x.ts', '~/.local/state/kira-runtime']) {
      const [record] = coerceExtractionResult({ records: [discovery({ scope: 'project', project: requested })] }, repoContext())
      expect(record?.scope).toBe('project')
      expect(record?.project).toBe(OTHER_PROJECT)
    }
  })

  it('sets context.project for context-carrying record types', () => {
    const [command] = coerceExtractionResult({
      records: [{
        type: 'command',
        command: 'bun test',
        exitCode: 0,
        outcome: 'success',
        sourceExcerpt: 'bun test',
        context: { intent: 'run kira tests' },
        project: 'kira-runtime'
      }]
    }, repoContext())
    expect(command?.project).toBe(OTHER_PROJECT)
    expect(command?.type === 'command' && command.context.project).toBe(OTHER_PROJECT)
  })

  it('narrows a shared-scope record only to an allowlisted non-session repo', () => {
    const invalid: Array<string | undefined> = []
    const records = coerceExtractionResult({
      records: [
        discovery({ scope: 'environment', project: 'kira-runtime' }),
        discovery({ scope: 'global', project: 'kira-runtime' })
      ]
    }, repoContext(), { onInvalidProject: requested => invalid.push(requested) })
    expect(records.map(r => [r.scope, r.project])).toEqual([
      ['project', OTHER_PROJECT],
      ['project', OTHER_PROJECT]
    ])
    expect(invalid).toEqual([])
  })

  it('keeps shared scope when project echoes the session repo, a sentinel, or an off-list label', () => {
    const invalid: Array<string | undefined> = []
    const requested = [SESSION_PROJECT, 'claude-memory', 'none', 'N/A', '(none)', 'unknown', 'invented-repo']
    const records = coerceExtractionResult({
      records: [
        ...requested.map(project => discovery({ scope: 'global', project })),
        ...requested.map(project => discovery({ scope: 'environment', project }))
      ]
    }, repoContext(), { onInvalidProject: value => invalid.push(value) })
    expect(records).toHaveLength(requested.length * 2)
    expect(records.slice(0, requested.length).every(r => r.scope === 'global' && r.project === '')).toBe(true)
    expect(records.slice(requested.length).every(r => r.scope === 'environment' && r.project === '')).toBe(true)
    expect(invalid).toEqual([])
  })

  it('keeps default attribution when project is omitted, blank, or a sentinel', () => {
    const inRepo = coerceExtractionResult({
      records: [discovery({ scope: 'project' }), discovery({ project: '  ' }), discovery({ scope: 'project', project: 'none' })]
    }, repoContext())
    expect(inRepo.map(r => [r.scope, r.project])).toEqual([
      ['project', SESSION_PROJECT],
      [undefined, SESSION_PROJECT],
      ['project', SESSION_PROJECT]
    ])

    const [inCatchAll] = coerceExtractionResult({ records: [discovery()] }, catchAllContext())
    expect(inCatchAll?.scope).toBe('environment')
    expect(inCatchAll?.project).toBe('')
  })

  it('drops and counts an explicit scope "project" record in a catch-all session that names no allowed repo', () => {
    const invalid: Array<string | undefined> = []
    const records = coerceExtractionResult({
      records: [
        discovery({ scope: 'project' }),
        discovery({ scope: 'project', project: 'none' }),
        discovery({ scope: 'project', project: 'invented-repo' }),
        discovery()
      ]
    }, catchAllContext(), { onInvalidProject: requested => invalid.push(requested) })
    expect(records.map(r => [r.scope, r.project])).toEqual([['environment', '']])
    expect(invalid).toEqual([undefined, undefined, 'invented-repo'])
  })

  it('attributes catch-all session records to the explicitly named allowlisted repo', () => {
    const [record] = coerceExtractionResult({ records: [discovery({ scope: 'project', project: 'kira-runtime' })] }, catchAllContext())
    expect(record?.scope).toBe('project')
    expect(record?.project).toBe(OTHER_PROJECT)
  })

  it('drops off-list projects instead of falling back to the open repo, and reports them', () => {
    const invalid: Array<string | undefined> = []
    const records = coerceExtractionResult(
      { records: [discovery({ scope: 'project', project: 'invented-repo' }), discovery({ scope: 'project' })] },
      repoContext(),
      { onInvalidProject: requested => invalid.push(requested) }
    )
    expect(records).toHaveLength(1)
    expect(records[0].project).toBe(SESSION_PROJECT)
    expect(invalid).toEqual(['invented-repo'])
  })

  it('accepts only the session project when no allowlist is supplied', () => {
    const invalid: Array<string | undefined> = []
    const records = coerceExtractionResult(
      { records: [discovery({ project: 'claude-memory' }), discovery({ project: 'kira-runtime' })] },
      repoContext({ allowedProjects: undefined }),
      { onInvalidProject: requested => invalid.push(requested) }
    )
    expect(records.map(r => r.project)).toEqual([SESSION_PROJECT])
    expect(invalid).toEqual(['kira-runtime'])
  })

  it('treats a catch-all directory as "no project" rather than an invented one', () => {
    const [record] = coerceExtractionResult({ records: [discovery({ project: '/home/luthriel' })] }, repoContext())
    expect(record?.project).toBe(SESSION_PROJECT)
  })

  it('lets an explicit allowlisted project rescue records from unresolved swarm worktrees', () => {
    const swarmContext = catchAllContext({ cwd: '/home/luthriel/.cache/codex-swarm/worktrees/abc1234/src' })
    expect(coerceExtractionResult({ records: [discovery({ scope: 'project' })] }, swarmContext)).toEqual([])
    const [record] = coerceExtractionResult({ records: [discovery({ scope: 'project', project: 'kira-runtime' })] }, swarmContext)
    expect(record?.project).toBe(OTHER_PROJECT)
  })
})

describe('extraction prompts and cache-stable tool schema', () => {
  const transcript = {
    sessionId: 's-attr',
    messages: [{ role: 'user' as const, text: 'Where does kira keep state?' }],
    events: [{ type: 'user' as const, text: 'Where does kira keep state?' }],
    toolCalls: [],
    toolResults: [],
    parseErrors: 0
  }

  it('renders allowed_projects in the user prompt only when non-empty', () => {
    const withList = buildUserPrompt(transcript, repoContext())
    expect(withList).toContain(`- allowed_projects: ${ALLOWED_PROJECTS.join(', ')}`)
    expect(withList).toContain(`- project: ${SESSION_PROJECT}`)

    const catchAll = buildUserPrompt(transcript, catchAllContext({ allowedProjects: [] }))
    expect(catchAll).not.toContain('allowed_projects')
    expect(catchAll).toContain('- project: (catch-all directory, no open repo)')
    expect(catchAll).not.toContain('project: none')
  })

  it('keeps the system prompt and emit_records tool identical across sessions and drops off-list records', async () => {
    const requests: LlmCompletionRequest[] = []
    const llm: LlmTransport = {
      complete: async req => {
        requests.push(req)
        return {
          toolUse: {
            name: 'emit_records',
            input: {
              records: [
                discovery({ scope: 'project', project: 'kira-runtime' }),
                discovery({ scope: 'project', project: 'not-allowed' })
              ]
            }
          },
          usage: { inputTokens: 10, outputTokens: 5, cacheCreationInputTokens: 0, cacheReadInputTokens: 0 }
        }
      }
    }
    const deps = { llm, model: 'claude-sonnet-5-5', maxTokens: 4000, clock: { now: () => 1000 } }

    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
    let first: Awaited<ReturnType<typeof extractRecordsCore>>
    try {
      first = await extractRecordsCore(transcript, repoContext(), deps)
      expect(warn).toHaveBeenCalledTimes(1)
      expect(String(warn.mock.calls[0][0])).toContain('not-allowed')
    } finally {
      warn.mockRestore()
    }
    await extractRecordsCore(transcript, catchAllContext({ allowedProjects: ['repo:other'] }), deps)

    expect(first.records.map(r => r.project)).toEqual([OTHER_PROJECT])
    expect(first.droppedInvalidProjectCount).toBe(1)
    expect(requests).toHaveLength(2)
    expect(requests[0].system).toEqual(requests[1].system)
    expect(requests[0].tools).toEqual(requests[1].tools)
    expect(requests[0].tools).toEqual([EMIT_RECORDS_TOOL])
  })

  it('instructs closed-list project attribution and strict environment scope (RC3)', () => {
    const prompt = buildExtractionSystemPrompt()
    expect(prompt).not.toContain('Project attribution is assigned automatically')
    expect(prompt).toContain('~/.local/state/<app>')
    expect(prompt).toContain('set "project" to the matching slug from allowed_projects')
    expect(prompt).toContain('Omit "project" when the record belongs to the session\'s open project')
    expect(prompt).toContain('Never invent a project outside allowed_projects')
    expect(prompt).toMatch(/scope "environment" is ONLY for cross-project host, OS, shell, workstation, or shared-infra facts/)
  })

  it('keeps errorText verbatim but placeholders one-off command arguments, and separates standing preferences (RC5)', () => {
    const prompt = buildExtractionSystemPrompt()
    expect(prompt).toContain('copy errorText EXACTLY (verbatim)')
    expect(prompt).toContain('with <placeholders>')
    for (const oneOff of ['PIDs', 'scratch/brain paths', '--out /tmp/', 'log redirects', 'commit SHAs']) {
      expect(prompt).toContain(oneOff)
    }
    expect(prompt).toContain('emit a discovery or procedure about the reusable part instead')
    expect(prompt).toContain('A standing preference is an ongoing rule the user explicitly intends to govern future tasks')
    expect(prompt).toContain('NOT a one-off task/migration decision')
    expect(prompt).toContain('NEVER use "critical" for speed tiers, model defaults, or routine workflow preferences')

    const userPrompt = buildUserPrompt(transcript, repoContext())
    expect(userPrompt).toContain('Keep errorText EXACT (verbatim). Keep commands verbatim except for <placeholders>')
  })
})
