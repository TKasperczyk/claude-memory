import { describe, expect, it } from 'bun:test'
import {
  analyzeAnthropicRequest,
  applyAnthropicAnchor,
  classifyAnthropicCompactionPromptTurn,
  extractAnthropicCwd,
  isAnthropicNonConversationObserveTurn
} from '../src/anthropic-parser.js'
import {
  extractCompactObserveSnapshot,
  isAnthropicSubagentHandbackPart
} from '../src/wire-utils.js'
import {
  extractEventsFromObservePayload,
  isCompactionPayload
} from '../src/session-wire-mapper.js'

function makeAnthropicBody(
  messages: Array<Record<string, unknown>>,
  overrides: Record<string, unknown> = {}
): Record<string, unknown> {
  return {
    model: 'claude-sonnet-4-5',
    max_tokens: 4096,
    stream: true,
    metadata: {
      user_id: JSON.stringify({
        device_id: 'dev_1',
        account_uuid: 'acct_1',
        session_id: 'sess-cc-1'
      })
    },
    tools: [
      {
        name: 'Bash',
        description: 'Run shell command',
        input_schema: { type: 'object', properties: { command: { type: 'string' } } },
        cache_control: { type: 'ephemeral', ttl: '1h' }
      }
    ],
    system: [
      { type: 'text', text: 'You are Claude Code.' },
      {
        type: 'text',
        text: '<env>\nPrimary working directory: /Users/alice/code/my-app\nPlatform: darwin\n</env>',
        cache_control: { type: 'ephemeral', ttl: '1h' }
      }
    ],
    messages,
    ...overrides
  }
}

const baseHeaders: Record<string, string> = {
  'x-app': 'cli',
  'user-agent': 'claude-cli/2.1.316 (external, cli)',
  'x-claude-code-session-id': 'sess-cc-1',
  'x-claude-code-request-class': 'main'
}

describe('anthropic-parser.ts — Claude Code /v1/messages analysis & in-place mutation', () => {
  it('rejects non-main, count_tokens, subagent, structured-output, and contradictory session requests', () => {
    const promptBody = makeAnthropicBody([{ role: 'user', content: 'Hello?' }])

    expect(
      analyzeAnthropicRequest({
        path: '/v1/messages/count_tokens',
        headers: baseHeaders,
        body: promptBody
      }).kind
    ).toBe('noop')

    expect(
      analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: baseHeaders,
        body: makeAnthropicBody([{ role: 'user', content: 'Hello?' }], { stream: false })
      }).kind
    ).toBe('noop')

    expect(
      analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: baseHeaders,
        body: makeAnthropicBody([{ role: 'user', content: 'Hello?' }], { tools: [] })
      }).kind
    ).toBe('noop')

    expect(
      analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: baseHeaders,
        body: makeAnthropicBody([{ role: 'user', content: 'Hello?' }], {
          output_config: { format: { type: 'json_schema' } }
        })
      }).kind
    ).toBe('noop')

    expect(
      analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: baseHeaders,
        body: makeAnthropicBody([{ role: 'user', content: 'Hello?' }], {
          output_format: { type: 'json_object' }
        })
      }).kind
    ).toBe('noop')

    expect(
      analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: baseHeaders,
        body: makeAnthropicBody([{ role: 'user', content: 'Hello?' }], {
          system: 'x-anthropic-billing-header: cc_is_subagent=true'
        })
      }).kind
    ).toBe('noop')

    const subHeaders: Array<Record<string, string>> = [
      { 'x-claude-code-agent-id': 'agent-1' },
      { 'x-claude-code-parent-agent-id': 'parent-1' },
      { 'x-claude-code-agent-type': 'explore' },
      { 'x-claude-code-request-class': 'background' }
    ]
    for (const subHeader of subHeaders) {
      expect(
        analyzeAnthropicRequest({
          path: '/v1/messages',
          headers: { ...baseHeaders, ...subHeader },
          body: promptBody
        }).kind
      ).toBe('noop')
    }

    // Contradictory header vs metadata.user_id.session_id
    expect(
      analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: { ...baseHeaders, 'x-claude-code-session-id': 'sess-other' },
        body: promptBody
      }).kind
    ).toBe('noop')

    // Invalid session IDs (whitespace, control chars, >200 chars)
    for (const badId of ['has space', 'has\ttab', 'a'.repeat(201)]) {
      expect(
        analyzeAnthropicRequest({
          path: '/v1/messages',
          headers: { ...baseHeaders, 'x-claude-code-session-id': badId },
          body: makeAnthropicBody([{ role: 'user', content: 'Hello?' }], { metadata: {} })
        }).kind
      ).toBe('noop')
    }

    // Non-CLI x-app values are rejected
    for (const badApp of ['', 'cli-other', 'web']) {
      expect(
        analyzeAnthropicRequest({
          path: '/v1/messages',
          headers: { ...baseHeaders, 'x-app': badApp },
          body: promptBody
        }).kind
      ).toBe('noop')
    }
  })

  it('accepts Claude --bg sessions (x-app: cli-bg) as main turns while still excluding subagents', () => {
    const promptBody = makeAnthropicBody([{ role: 'user', content: 'How do I deploy?' }])
    const bgHeaders = { ...baseHeaders, 'x-app': 'cli-bg' }

    const mainRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: bgHeaders,
      body: promptBody
    })
    expect(mainRes.eligible).toBe(true)
    expect(mainRes.kind).toBe('prompt')

    expect(
      analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: { ...bgHeaders, 'x-claude-code-agent-id': 'agent-bg-1' },
        body: promptBody
      }).kind
    ).toBe('noop')
  })

  it('detects compaction-only headers plus x-claude-code-request-class=compaction, and marks x-claude-code-context-compacted as post-compaction main turn', () => {
    const body = makeAnthropicBody([{ role: 'user', content: 'Compact history.' }], {
      stream: false,
      tools: []
    })

    const compactionHeaders: Array<Record<string, string>> = [
      { 'x-cc-compaction-request': '1' },
      { 'x-claude-code-compaction': 'true' },
      { 'x-claude-code-request-class': 'compaction' }
    ]
    for (const hdr of compactionHeaders) {
      const res = analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: { ...baseHeaders, ...hdr },
        body
      })
      expect(res.eligible).toBe(true)
      expect(res.kind).toBe('compaction')
      expect(res.isCompactionRequest).toBe(true)
      expect(res.portableProject.project).toBe('repo:my-app')
    }

    const postCompactBody = makeAnthropicBody([{ role: 'user', content: 'Continue debugging after compaction.' }])
    const postRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'x-claude-code-context-compacted': 'manual' },
      body: postCompactBody
    })
    expect(postRes.eligible).toBe(true)
    expect(postRes.kind).toBe('prompt')
    expect(postRes.isCompactionRequest).toBe(false)
    expect(postRes.isPostCompaction).toBe(true)
    expect(postRes.prompt?.cleanText).toBe('Continue debugging after compaction.')
  })

  it('strips machine tags, extracts portable project, classifies prompts vs failed Bash vs non-shell errors, and extracts last 4 turns', () => {
    // 1. Multi-block message with <system-reminder> and <bash-*> stripped cleanly
    const multiBlock = makeAnthropicBody([
      {
        role: 'user',
        content: [
          { type: 'text', text: '<system-reminder>SECRET_TOKEN_XYZ</system-reminder>' },
          { type: 'text', text: '<local-command-stdout>ok</local-command-stdout>' },
          { type: 'text', text: 'How do we configure Redis?', cache_control: { type: 'ephemeral', ttl: '1h' } }
        ]
      }
    ])
    const resPrompt = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: multiBlock
    })
    expect(resPrompt.eligible).toBe(true)
    expect(resPrompt.kind).toBe('prompt')
    expect(resPrompt.cwd).toBe('/Users/alice/code/my-app')
    expect(resPrompt.portableProject).toEqual({
      scope: 'project',
      project: 'repo:my-app',
      cwd: '/Users/alice/code/my-app'
    })
    expect(resPrompt.prompt?.cleanText).toBe('How do we configure Redis?')
    expect(resPrompt.prompt?.cleanText).not.toContain('SECRET_TOKEN_XYZ')
    expect(resPrompt.prompt?.occurrenceIdx).toBe(0)

    // 2. Tag-only user turn -> replay (no prompt)
    const tagOnly = makeAnthropicBody([
      {
        role: 'user',
        content: '<task-notification>background task finished</task-notification><bash-exit-code>0</bash-exit-code>'
      }
    ])
    expect(
      analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: baseHeaders,
        body: tagOnly
      }).kind
    ).toBe('replay')

    // 3. Failed Bash tool_use and server_tool_use -> failure
    const failedBash = makeAnthropicBody([
      { role: 'user', content: 'Run tests' },
      {
        role: 'assistant',
        content: [{ type: 'server_tool_use', id: 'toolu_srv_1', name: 'Bash', input: { command: 'bun test' } }]
      },
      {
        role: 'user',
        content: [
          {
            type: 'tool_result',
            tool_use_id: 'toolu_srv_1',
            is_error: true,
            content: 'Exit code 1\nCannot find module'
          }
        ]
      }
    ])
    const resFailure = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: failedBash
    })
    expect(resFailure.kind).toBe('failure')
    expect(resFailure.failure?.toolUseId).toBe('toolu_srv_1')
    expect(resFailure.failure?.toolName).toBe('Bash')
    expect(resFailure.failure?.command).toBe('bun test')
    expect(resFailure.failure?.errorText).toContain('Cannot find module')

    // 4. Non-shell tool error (Read / Edit / Grep) -> replay (NOT failure)
    const failedRead = makeAnthropicBody([
      { role: 'user', content: 'Read file' },
      {
        role: 'assistant',
        content: [{ type: 'tool_use', id: 'toolu_read_1', name: 'Read', input: { file_path: 'x.ts' } }]
      },
      {
        role: 'user',
        content: [{ type: 'tool_result', tool_use_id: 'toolu_read_1', is_error: true, content: 'ENOENT' }]
      }
    ])
    expect(
      analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: baseHeaders,
        body: failedRead
      }).kind
    ).toBe('replay')

    // 5. Last 4 prior turns in a 6-turn conversation (Turn 1 omitted, Turns 2-5 kept)
    const sixTurnMsgs: Array<Record<string, unknown>> = []
    for (let t = 1; t <= 5; t += 1) {
      sixTurnMsgs.push({
        role: 'user',
        content: `<system-reminder>hidden-${t}</system-reminder>User turn ${t}`
      })
      sixTurnMsgs.push({ role: 'assistant', content: `Assistant reply ${t}` })
    }
    sixTurnMsgs.push({ role: 'user', content: 'Current turn 6' })

    const resTurns = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody(sixTurnMsgs)
    })
    expect(resTurns.prompt?.turns).toEqual([
      { user: 'User turn 2', assistant: 'Assistant reply 2' },
      { user: 'User turn 3', assistant: 'Assistant reply 3' },
      { user: 'User turn 4', assistant: 'Assistant reply 4' },
      { user: 'User turn 5', assistant: 'Assistant reply 5' }
    ])
  })

  it('injects and replays purely in-place, preserving cache_control, 0 extra blocks, duplicate prompt occurrenceIdx, and image-only safety', () => {
    const duplicateBody = makeAnthropicBody([
      {
        role: 'user',
        content: [
          { type: 'text', text: '<system-reminder>sys</system-reminder>' },
          {
            type: 'text',
            text: 'Check SQLite WAL config',
            cache_control: { type: 'ephemeral', ttl: '1h' }
          }
        ]
      },
      { role: 'assistant', content: 'WAL is enabled.' },
      { role: 'user', content: 'Check SQLite WAL config' }
    ])

    const analyzed = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: duplicateBody
    })
    expect(analyzed.anchorsInRequest).toHaveLength(2)
    expect(analyzed.anchorsInRequest[0]!.occurrenceIdx).toBe(0)
    expect(analyzed.anchorsInRequest[1]!.occurrenceIdx).toBe(1)
    expect(analyzed.prompt?.occurrenceIdx).toBe(1)

    // Replay ONLY occurrence 0 into messages[0] via single-pass anchorTargets
    const replayed = applyAnthropicAnchor(
      duplicateBody,
      {
        anchorKey: analyzed.anchorsInRequest[0]!.anchorKey,
        occurrenceIdx: 0
      },
      '<prior-knowledge>\nWAL_FACT\n</prior-knowledge>',
      analyzed.anchorTargets
    )
    expect(replayed).toBe(true)

    // Omitting anchorTargets returns false cleanly (dead fallback scanner removed)
    expect(
      applyAnthropicAnchor(
        duplicateBody,
        {
          anchorKey: analyzed.anchorsInRequest[1]!.anchorKey,
          occurrenceIdx: 1
        },
        '<prior-knowledge>\nNO_FALLBACK\n</prior-knowledge>'
      )
    ).toBe(false)

    const msgs = duplicateBody.messages as Array<Record<string, unknown>>
    const msg0Content = msgs[0]!.content as Array<Record<string, unknown>>
    expect(msg0Content).toHaveLength(2)
    expect(msg0Content[1]!.cache_control).toEqual({ type: 'ephemeral', ttl: '1h' })
    expect(msg0Content[1]!.text).toContain('WAL_FACT')
    // Second occurrence untouched!
    expect(msgs[2]!.content).toBe('Check SQLite WAL config')

    // Replaying again does not double-inject
    expect(
      applyAnthropicAnchor(
        duplicateBody,
        {
          anchorKey: analyzed.anchorsInRequest[0]!.anchorKey,
          occurrenceIdx: 0
        },
        '<prior-knowledge>\nWAL_FACT\n</prior-knowledge>',
        analyzed.anchorTargets
      )
    ).toBe(false)

    // Image-only failed tool_result has no text slot -> applyAnthropicAnchor returns false without adding blocks
    const imageOnlyFail = makeAnthropicBody([
      { role: 'user', content: 'Check screenshot' },
      {
        role: 'assistant',
        content: [{ type: 'tool_use', id: 'toolu_img_1', name: 'Bash', input: { command: 'shot' } }]
      },
      {
        role: 'user',
        content: [
          {
            type: 'tool_result',
            tool_use_id: 'toolu_img_1',
            is_error: true,
            content: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'AA==' } }]
          }
        ]
      }
    ])
    const imgAnalysis = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: imageOnlyFail
    })
    expect(imgAnalysis.kind).toBe('failure')
    const injectedImg = applyAnthropicAnchor(
      imageOnlyFail,
      {
        anchorKey: imgAnalysis.failure!.anchorKey,
        occurrenceIdx: 0
      },
      '<known-failure-matches>x</known-failure-matches>',
      imgAnalysis.anchorTargets
    )
    expect(injectedImg).toBe(false)
    const imgToolResult = ((imageOnlyFail.messages as Array<Record<string, unknown>>)[2]!.content as Array<Record<string, unknown>>)[0]!
    expect(imgToolResult.content as unknown[]).toHaveLength(1)
  })

  it('matches bridge parity for shell_command failure, case-sensitive request-class, and empty tool_use_id', () => {
    // 1. shell_command tool failure classifies as failure
    const shellCmdFailure = makeAnthropicBody([
      { role: 'user', content: 'Run check' },
      {
        role: 'assistant',
        content: [{ type: 'tool_use', id: 'tu_shell_cmd', name: 'shell_command', input: { command: 'pnpm test' } }]
      },
      {
        role: 'user',
        content: [{ type: 'tool_result', tool_use_id: 'tu_shell_cmd', is_error: true, content: 'Exit code 1' }]
      }
    ])
    const shellRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: shellCmdFailure
    })
    expect(shellRes.eligible).toBe(true)
    expect(shellRes.kind).toBe('failure')
    expect(shellRes.failure?.toolName).toBe('shell_command')

    // 2. Non-exact x-claude-code-request-class ('MAIN') is rejected as noop (matching bridge/claude-code-request)
    const upperMain = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'x-claude-code-request-class': 'MAIN' },
      body: makeAnthropicBody([{ role: 'user', content: 'Hello?' }])
    })
    expect(upperMain.eligible).toBe(false)
    expect(upperMain.kind).toBe('noop')

    // 3. Empty/missing tool_use_id on failed tool_result does not classify as failure
    const emptyIdFailure = makeAnthropicBody([
      { role: 'user', content: 'Check error' },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: '', is_error: true, content: 'Exit code 1' },
          { type: 'text', text: 'Why did this fail?' }
        ]
      }
    ])
    const emptyIdRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: emptyIdFailure
    })
    expect(emptyIdRes.eligible).toBe(true)
    expect(emptyIdRes.kind).toBe('prompt')
  })

  it('keeps unclosed tag mentions in user prose, restricts git-remote hints to <env>, accepts empty param sessionId, and resolves duplicate anchors in O(1)', () => {
    // 1. Unclosed tag in user prose must NOT truncate to EOF
    const proseTagBody = makeAnthropicBody([
      {
        role: 'user',
        content: 'Why is <system-reminder> showing up in my debug logs? How do I disable it?'
      }
    ])
    const proseRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: proseTagBody
    })
    expect(proseRes.kind).toBe('prompt')
    expect(proseRes.prompt?.cleanText).toBe(
      'Why is <system-reminder> showing up in my debug logs? How do I disable it?'
    )

    // 2. Git URL in CLAUDE.md / system instructions outside <env> must NOT hijack portableProject
    const claudeMdBody = makeAnthropicBody([{ role: 'user', content: 'Check tests' }], {
      system: [
        { type: 'text', text: 'Global CLAUDE.md: install tooling from git@github.com:unrelated/cli.git' },
        { type: 'text', text: '<env>\nPrimary working directory: /Users/alice/code/my-app\n</env>' }
      ]
    })
    const claudeMdRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: claudeMdBody
    })
    expect(claudeMdRes.portableProject).toEqual({
      scope: 'project',
      project: 'repo:my-app',
      cwd: '/Users/alice/code/my-app'
    })

    // Git URL explicitly INSIDE <env> stays as remoteSlug metadata while project remains deterministic repo:<basename>
    const envRemoteBody = makeAnthropicBody([{ role: 'user', content: 'Check tests' }], {
      system: [
        {
          type: 'text',
          text: '<env>\nPrimary working directory: /Users/alice/code/my-app\norigin https://github.com/acme/my-app.git\n</env>'
        }
      ]
    })
    const envRemoteRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: envRemoteBody
    })
    expect(envRemoteRes.portableProject).toEqual({
      scope: 'project',
      project: 'repo:my-app',
      cwd: '/Users/alice/code/my-app',
      remoteSlug: 'git:github.com/acme/my-app'
    })

    // 3. Empty string param sessionId falls back to valid wire sessionId (e.g. missing X-Memory-Session-Id)
    const emptyParamRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: proseTagBody,
      sessionId: ''
    })
    expect(emptyParamRes.eligible).toBe(true)
    expect(emptyParamRes.sessionId).toBe('sess-cc-1')

    // Explicitly invalid non-empty param sessionId still rejects as noop
    const invalidParamRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: proseTagBody,
      sessionId: 'invalid id'
    })
    expect(invalidParamRes.eligible).toBe(false)
    expect(invalidParamRes.kind).toBe('noop')

    // 4. Single-pass anchorTargets stays immune to embedded closing tags in replayed text
    const dupBody = makeAnthropicBody([
      { role: 'user', content: 'Explain tag stripping' },
      { role: 'assistant', content: 'Sure.' },
      { role: 'user', content: 'Explain tag stripping' }
    ])
    const dupRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: dupBody
    })
    expect(dupRes.anchorTargets?.size).toBe(2)
    expect(
      applyAnthropicAnchor(
        dupBody,
        {
          anchorKey: dupRes.anchorsInRequest[0]!.anchorKey,
          occurrenceIdx: 0
        },
        '<prior-knowledge>\nBeware </prior-knowledge> inside records\n</prior-knowledge>',
        dupRes.anchorTargets
      )
    ).toBe(true)
    expect(
      applyAnthropicAnchor(
        dupBody,
        {
          anchorKey: dupRes.prompt!.anchorKey,
          occurrenceIdx: 1
        },
        '<prior-knowledge>\nSECOND_TURN\n</prior-knowledge>',
        dupRes.anchorTargets
      )
    ).toBe(true)
    const dupMsgs = dupBody.messages as Array<{ content: string }>
    expect(dupMsgs[0]!.content).toContain('Beware </prior-knowledge>')
    expect(dupMsgs[2]!.content).toContain('SECOND_TURN')
  })

  it('extracts CWD and portable repo:<name> from real captured Claude Code 2.1.331 bulleted system prompt without <env> tags (Bug #2)', () => {
    const realClaudeCodeSystem = [
      {
        type: 'text',
        text: 'x-anthropic-billing-header: cc_version=2.1.331.abc; cc_entrypoint=cli; cch=00000;'
      },
      {
        type: 'text',
        text: 'You are Claude Code, Anthropic\'s official CLI for Claude.',
        cache_control: { type: 'ephemeral', ttl: '1h' }
      },
      {
        type: 'text',
        text: [
          'Here is useful information about the environment you are running in:',
          ' - Primary working directory: /home/luthriel/Programming/claude-memory',
          ' - Is directory a git repo: Yes',
          ' - Platform: linux',
          ' - Shell: bash',
          ' - OS Version: Linux 6.12.0',
          ' - Today\'s date: 2026-11-24'
        ].join('\n'),
        cache_control: { type: 'ephemeral', ttl: '1h' }
      }
    ]

    const body = makeAnthropicBody(
      [{ role: 'user', content: 'Where is hybrid search implemented?' }],
      { system: realClaudeCodeSystem }
    )
    const res = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: {
        ...baseHeaders,
        'user-agent': 'claude-cli/2.1.331 (external, cli)'
      },
      body
    })

    expect(res.eligible).toBe(true)
    expect(res.kind).toBe('prompt')
    expect(res.cwd).toBe('/home/luthriel/Programming/claude-memory')
    expect(res.portableProject).toEqual({
      scope: 'project',
      project: 'repo:claude-memory',
      cwd: '/home/luthriel/Programming/claude-memory'
    })

    // Also supports *, • bullets, CRLF, and bulleted <env> blocks
    expect(extractAnthropicCwd(' * Primary working directory: /srv/star-repo\r\n')).toBe('/srv/star-repo')
    expect(extractAnthropicCwd('  • Primary working directory: /srv/bullet-repo  ')).toBe('/srv/bullet-repo')
    expect(
      extractAnthropicCwd(
        'Primary working directory: /outside/ignored\n<env>\n - Primary working directory: /inside/env-repo\n</env>'
      )
    ).toBe('/inside/env-repo')
  })

  it('populates sessionId and anchorTargets even on compaction, non-streaming, missing tools, and subagent requests for prompt-cache replay (Bug #1)', () => {
    const historyMsgs = [
      { role: 'user', content: 'How does WAL mode work?' },
      { role: 'assistant', content: 'WAL allows concurrent readers.' },
      { role: 'user', content: 'Follow-up turn' }
    ]

    // 1. Non-streaming retry
    const nonStream = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody(historyMsgs, { stream: false })
    })
    expect(nonStream.eligible).toBe(false)
    expect(nonStream.kind).toBe('noop')
    expect(nonStream.sessionId).toBe('sess-cc-1')
    expect(nonStream.anchorsInRequest).toHaveLength(2)
    expect(nonStream.anchorTargets?.size).toBe(2)

    // 2. Missing tools
    const noTools = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody(historyMsgs, { tools: [] })
    })
    expect(noTools.eligible).toBe(false)
    expect(noTools.kind).toBe('noop')
    expect(noTools.sessionId).toBe('sess-cc-1')
    expect(noTools.anchorTargets?.size).toBe(2)

    // 3. Subagent carrying parent history
    const subagent = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'x-claude-code-agent-id': 'sub-1' },
      body: makeAnthropicBody(historyMsgs)
    })
    expect(subagent.eligible).toBe(false)
    expect(subagent.kind).toBe('noop')
    expect(subagent.isCompactionRequest).toBe(false)
    expect(subagent.sessionId).toBe('sess-cc-1')
    expect(subagent.anchorTargets?.size).toBe(2)

    // 4. Compaction request retains all history anchors so compaction hits prompt cache
    const compact = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'x-claude-code-compaction': '1' },
      body: makeAnthropicBody(historyMsgs, { stream: false, tools: [] })
    })
    expect(compact.eligible).toBe(true)
    expect(compact.kind).toBe('compaction')
    expect(compact.isCompactionRequest).toBe(true)
    expect(compact.sessionId).toBe('sess-cc-1')
    expect(compact.anchorsInRequest).toHaveLength(2)
    expect(compact.anchorTargets?.size).toBe(2)
  })

  it('extractCompactObserveSnapshot strips base64/images/documents/thinking/tools while keeping text turns and project metadata (Bug #7)', () => {
    const bigBase64 = 'A'.repeat(2048)
    const body = makeAnthropicBody(
      [
        {
          role: 'user',
          content: [
            { type: 'image', source: { type: 'base64', media_type: 'image/png', data: bigBase64 } },
            { type: 'document', source: { type: 'base64', media_type: 'application/pdf', data: bigBase64 } },
            {
              type: 'text',
              text: `<prior-knowledge>INJECTED_SECRET</prior-knowledge>\nCheck screenshot data:image/png;base64,${bigBase64} please`
            }
          ]
        },
        {
          role: 'assistant',
          content: [
            { type: 'thinking', thinking: 'internal chain of thought' },
            { type: 'text', text: 'Inspecting the build logs.' },
            {
              type: 'tool_use',
              id: 'tu_1',
              name: 'Bash',
              input: { command: 'bun test', data: bigBase64 }
            }
          ]
        },
        {
          role: 'user',
          content: [
            {
              type: 'tool_result',
              tool_use_id: 'tu_1',
              is_error: false,
              content: [
                { type: 'image', source: { type: 'base64', media_type: 'image/png', data: bigBase64 } },
                { type: 'text', text: 'All tests passed' }
              ]
            }
          ]
        }
      ],
      {
        system: [{ type: 'text', text: ' - Primary working directory: /home/dev/widget-svc' }]
      }
    )

    const analyzed = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body
    })
    const snapshot = extractCompactObserveSnapshot(analyzed, body, '/v1/messages')
    expect(snapshot).not.toBeNull()
    expect(snapshot!.provider).toBe('anthropic')
    expect(snapshot!.path).toBe('/v1/messages')
    expect(snapshot!.sessionId).toBe('sess-cc-1')
    expect(snapshot!.cwd).toBe('/home/dev/widget-svc')
    expect(snapshot!.portableProject.project).toBe('repo:widget-svc')
    expect('tools' in snapshot!.requestBody).toBe(false)
    expect('system' in snapshot!.requestBody).toBe(false)

    const serialized = JSON.stringify(snapshot!.requestBody)
    expect(serialized).not.toContain(bigBase64)
    expect(serialized).not.toContain('INJECTED_SECRET')
    expect(serialized).not.toContain('internal chain of thought')
    expect(serialized).toContain('[base64-omitted]')
    expect(serialized).toContain('[binary-omitted]')
    expect(serialized).toContain('Inspecting the build logs.')
    expect(serialized).toContain('bun test')
    expect(serialized).toContain('All tests passed')
  })

  it('extracts CWD and repo:<name> from Claude Code 2.1.332+ <system-reminder> # Environment block in messages[0] when body.system omits it', () => {
    const cc21332Body = makeAnthropicBody(
      [
        {
          role: 'user',
          content: [
            {
              type: 'text',
              text: [
                '<system-reminder>',
                '# Environment',
                'You have been invoked in the following environment: ',
                ' - Primary working directory: /mnt/Programming/claude-memory',
                ' - Is a git repository: true',
                ' - Platform: linux',
                '</system-reminder>'
              ].join('\n')
            },
            { type: 'text', text: 'Where is the reranker configured?' }
          ]
        }
      ],
      {
        system: [{ type: 'text', text: 'You are Claude Code.\n# Environment' }]
      }
    )

    const res = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'user-agent': 'claude-cli/2.1.332 (external, cli)' },
      body: cc21332Body
    })
    expect(res.eligible).toBe(true)
    expect(res.kind).toBe('prompt')
    expect(res.cwd).toBe('/mnt/Programming/claude-memory')
    expect(res.portableProject).toEqual({
      scope: 'project',
      project: 'repo:claude-memory',
      cwd: '/mnt/Programming/claude-memory'
    })
    expect(res.prompt?.cleanText).toBe('Where is the reranker configured?')

    const snap = extractCompactObserveSnapshot(res, cc21332Body, '/v1/messages')
    expect(snap?.cwd).toBe('/mnt/Programming/claude-memory')
    expect(snap?.portableProject.project).toBe('repo:claude-memory')

    // Ignores non-path prose, plain text, reminders without `# Environment`, and later turns
    expect(
      extractAnthropicCwd('', [
        { role: 'user', content: 'Primary working directory: /spoofed/plain-text' }
      ])
    ).toBeUndefined()
    expect(
      extractAnthropicCwd('', [
        {
          role: 'user',
          content: [
            { type: 'text', text: '<system-reminder>Hook note:\nPrimary working directory: /spoofed/no-heading</system-reminder>' },
            { type: 'text', text: '<system-reminder>\n# Environment\n - Primary working directory: /real/project-dir\n</system-reminder>' }
          ]
        }
      ])
    ).toBe('/real/project-dir')
    expect(
      extractAnthropicCwd('', [
        { role: 'user', content: 'Turn 1 without env' },
        { role: 'assistant', content: 'ok' },
        { role: 'user', content: '<system-reminder>\n# Environment\n - Primary working directory: /spoofed/later-turn\n</system-reminder>' }
      ])
    ).toBeUndefined()
    expect(
      extractAnthropicCwd('', [
        { role: 'user', content: '<system-reminder>\n# Environment\n - Primary working directory: not-a-path\n</system-reminder>' }
      ])
    ).toBeUndefined()
  })

  it('handles Claude Code 2.1.334+ inline role=system messages for CWD extraction, turn classification, failure lookup, and observe cursors', () => {
    // Turn 1: messages[0] is user prompt, messages[1] is inline role=system array with # Environment
    const userMsg0 = {
      role: 'user',
      content: [
        { type: 'text', text: '<system-reminder>\n# gitStatus\nCurrent branch: main\n</system-reminder>' },
        { type: 'text', text: 'How does the memory bridge handle retries?' }
      ]
    }
    const turn1Body = makeAnthropicBody(
      [
        userMsg0,
        {
          role: 'system',
          content: [
            {
              type: 'text',
              text: [
                '# Environment',
                'You have been invoked in the following environment: ',
                ' - Primary working directory: /mnt/Programming/ai-proxy',
                ' - Is a git repository: true',
                ' - Platform: linux'
              ].join('\n')
            }
          ]
        }
      ],
      {
        system: [{ type: 'text', text: 'You are Claude Code.\n# Environment' }]
      }
    )

    const turn1 = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'user-agent': 'claude-cli/2.1.335 (external, cli)' },
      body: turn1Body
    })
    expect(turn1.eligible).toBe(true)
    expect(turn1.kind).toBe('prompt')
    expect(turn1.cwd).toBe('/mnt/Programming/ai-proxy')
    expect(turn1.portableProject).toEqual({
      scope: 'project',
      project: 'repo:ai-proxy',
      cwd: '/mnt/Programming/ai-proxy'
    })
    expect(turn1.prompt?.cleanText).toBe('How does the memory bridge handle retries?')
    expect(turn1.prompt?.turns).toEqual([])

    const turn1Snap = extractCompactObserveSnapshot(turn1, turn1Body, '/v1/messages')
    expect(turn1Snap?.cwd).toBe('/mnt/Programming/ai-proxy')
    expect(turn1Snap?.portableProject.project).toBe('repo:ai-proxy')

    // Turn 2: messages[1] role=system becomes a plain string; failed Bash tool_result followed by trailing role=system
    const sysMsgStr = {
      role: 'system',
      content: '# Environment\nYou have been invoked in the following environment:\n - Primary working directory: /mnt/Programming/ai-proxy\n - Platform: linux'
    }
    const turn2FailBody = makeAnthropicBody(
      [
        userMsg0,
        sysMsgStr,
        {
          role: 'assistant',
          content: [
            { type: 'tool_use', id: 'toolu_cc335', name: 'Bash', input: { command: 'bun test' } }
          ]
        },
        {
          role: 'user',
          content: [
            { type: 'tool_result', tool_use_id: 'toolu_cc335', is_error: true, content: 'error: ECONNREFUSED' }
          ]
        },
        {
          role: 'system',
          content: [{ type: 'text', text: 'ToolSearch is no longer available. Tools are loaded inline.' }]
        }
      ],
      {
        system: [{ type: 'text', text: 'You are Claude Code.' }]
      }
    )

    const turn2Fail = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'user-agent': 'claude-cli/2.1.335 (external, cli)' },
      body: turn2FailBody
    })
    expect(turn2Fail.eligible).toBe(true)
    expect(turn2Fail.kind).toBe('failure')
    expect(turn2Fail.cwd).toBe('/mnt/Programming/ai-proxy')
    expect(turn2Fail.failure?.toolUseId).toBe('toolu_cc335')
    expect(turn2Fail.failure?.command).toBe('bun test')

    // Turn 3: follow-up user prompt followed by trailing role=system extracts prior turns cleanly
    const turn3PromptBody = makeAnthropicBody(
      [
        userMsg0,
        sysMsgStr,
        { role: 'assistant', content: [{ type: 'text', text: 'It retries on 429.' }] },
        { role: 'user', content: [{ type: 'text', text: 'What about timeouts?' }] },
        { role: 'system', content: 'ToolSearch is no longer available.' }
      ],
      { system: [{ type: 'text', text: 'You are Claude Code.' }] }
    )
    const turn3Prompt = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'user-agent': 'claude-cli/2.1.335 (external, cli)' },
      body: turn3PromptBody
    })
    expect(turn3Prompt.kind).toBe('prompt')
    expect(turn3Prompt.prompt?.cleanText).toBe('What about timeouts?')
    expect(turn3Prompt.prompt?.turns).toEqual([
      { user: 'How does the memory bridge handle retries?', assistant: 'It retries on 429.' }
    ])

    // Inline role=system without # Environment heading or plausible path is ignored
    expect(
      extractAnthropicCwd('', [
        { role: 'system', content: 'Primary working directory: /no/heading' }
      ])
    ).toBeUndefined()
    expect(
      extractAnthropicCwd('', [
        { role: 'system', content: '# Environment\n - Primary working directory: not-a-path' }
      ])
    ).toBeUndefined()

    // Observe mapper across raw Turn 1 [U0, S1] -> raw Turn 2 [U0, S1_mutated, A1, U2, S_tail]
    const obs1 = extractEventsFromObservePayload(
      {
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-cc335',
        namespace: 'ns-cc335',
        requestBody: turn1Body,
        assistantText: 'It retries on 429.'
      },
      { existingEventCount: 0, nowMs: 1000 }
    )
    expect(obs1.cwd).toBe('/mnt/Programming/ai-proxy')
    expect(obs1.project).toBe('repo:ai-proxy')
    expect(obs1.events.map(e => e.type)).toEqual(['user', 'assistant'])
    expect(obs1.ingestCursor?.msgCount).toBe(1)

    const obs2 = extractEventsFromObservePayload(
      {
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-cc335',
        namespace: 'ns-cc335',
        requestBody: turn3PromptBody,
        assistantText: 'Prepare times out at 3.5s.'
      },
      {
        existingEventCount: obs1.events.length,
        hasPriorWatermark: true,
        lastIngestedMsgCount: obs1.ingestCursor?.msgCount,
        lastIngestedTailHash: obs1.ingestCursor?.tailHash,
        lastEventWasAssistantOrToolCall: true,
        nowMs: 2000
      }
    )
    expect(obs2.cwd).toBe('/mnt/Programming/ai-proxy')
    expect(obs2.project).toBe('repo:ai-proxy')
    // Must skip S1 and already-observed A1, ingest U2 + A2 without duplicating A1 or dropping U2 behind S_tail
    expect(obs2.events.map(e => ({ type: e.type, text: 'text' in e ? e.text : undefined }))).toEqual([
      { type: 'user', text: 'What about timeouts?' },
      { type: 'assistant', text: 'Prepare times out at 3.5s.' }
    ])

    // Continuing session without cursor fallback still lands on last non-system message, never trailing role=system
    const obsFallback = extractEventsFromObservePayload(
      {
        provider: 'anthropic',
        path: '/v1/messages',
        sessionId: 'sess-cc335',
        namespace: 'ns-cc335',
        requestBody: turn3PromptBody,
        assistantText: 'Fallback reply'
      },
      { existingEventCount: 2, hasPriorWatermark: true, nowMs: 3000 }
    )
    expect(obsFallback.events.map(e => ({ type: e.type, text: 'text' in e ? e.text : undefined }))).toEqual([
      { type: 'user', text: 'What about timeouts?' },
      { type: 'assistant', text: 'Fallback reply' }
    ])

    // Precedence: inline role=system # Environment beats generic top-level prose, while top-level <env> still wins
    expect(
      extractAnthropicCwd(
        'Example docs:\nWorking directory: /example/repo',
        [userMsg0, sysMsgStr]
      )
    ).toBe('/mnt/Programming/ai-proxy')
    expect(
      extractAnthropicCwd(
        '<env>\nPrimary working directory: /legacy/env-repo\n</env>',
        [userMsg0, sysMsgStr]
      )
    ).toBe('/legacy/env-repo')

    // progressBytes and itemCount exclude inline role=system so a large env block cannot mask anchorless rewind
    const largeSys = { role: 'system', content: `# Environment\n - Primary working directory: /mnt/Programming/ai-proxy\n${'x'.repeat(3400)}` }
    const preRewind = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'user-agent': 'claude-cli/2.1.335 (external, cli)' },
      body: makeAnthropicBody([
        { role: 'user', content: 'A'.repeat(900) },
        largeSys,
        { role: 'assistant', content: 'B'.repeat(900) },
        { role: 'user', content: 'next' }
      ])
    })
    const postRewind = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'user-agent': 'claude-cli/2.1.335 (external, cli)' },
      body: makeAnthropicBody([
        { role: 'user', content: 'summary' },
        largeSys
      ])
    })
    expect(preRewind.itemCount).toBe(3)
    expect(postRewind.itemCount).toBe(1)
    expect(postRewind.progressBytes).toBeLessThan(preRewind.progressBytes * 0.5)

    // Raw <-> compact cursor parity with 2 inline role=system entries + consecutive identical "continue" prompts
    const longPrompt = 'P'.repeat(34_000)
    const rawContinue1Body = makeAnthropicBody([
      { role: 'user', content: longPrompt },
      largeSys,
      { role: 'assistant', content: 'reply 0' },
      { role: 'user', content: 'continue' },
      { role: 'system', content: 'ToolSearch notice' }
    ])
    const rawContinue2Body = makeAnthropicBody([
      { role: 'user', content: longPrompt },
      largeSys,
      { role: 'assistant', content: 'reply 0' },
      { role: 'user', content: 'continue' },
      { role: 'system', content: 'ToolSearch notice' },
      { role: 'assistant', content: 'reply 1' },
      { role: 'user', content: 'continue' }
    ])
    const snap1 = extractCompactObserveSnapshot(
      analyzeAnthropicRequest({ path: '/v1/messages', headers: baseHeaders, body: rawContinue1Body }),
      rawContinue1Body,
      '/v1/messages'
    )
    const snap2 = extractCompactObserveSnapshot(
      analyzeAnthropicRequest({ path: '/v1/messages', headers: baseHeaders, body: rawContinue2Body }),
      rawContinue2Body,
      '/v1/messages'
    )

    // Raw -> Compact: must NOT drop second "continue"
    const rawToCompact1 = extractEventsFromObservePayload(
      { provider: 'anthropic', path: '/v1/messages', sessionId: 'sess-rc', namespace: 'ns-rc', requestBody: rawContinue1Body, assistantText: 'reply 1' },
      { existingEventCount: 0, nowMs: 1000 }
    )
    const rawToCompact2 = extractEventsFromObservePayload(
      { provider: 'anthropic', path: '/v1/messages', sessionId: 'sess-rc', namespace: 'ns-rc', assistantText: 'reply 2' },
      {
        existingEventCount: rawToCompact1.events.length,
        hasPriorWatermark: true,
        lastIngestedMsgCount: rawToCompact1.ingestCursor?.msgCount,
        lastIngestedTailHash: rawToCompact1.ingestCursor?.tailHash,
        lastEventWasAssistantOrToolCall: true,
        snapshot: snap2,
        nowMs: 2000
      }
    )
    expect(rawToCompact2.events.map(e => ({ type: e.type, text: 'text' in e ? e.text : undefined }))).toEqual([
      { type: 'user', text: 'continue' },
      { type: 'assistant', text: 'reply 2' }
    ])

    // Compact -> Raw: must NOT duplicate earlier "continue" or "reply 1"
    const compactToRaw1 = extractEventsFromObservePayload(
      { provider: 'anthropic', path: '/v1/messages', sessionId: 'sess-cr', namespace: 'ns-cr', assistantText: 'reply 1' },
      { existingEventCount: 0, snapshot: snap1, nowMs: 1000 }
    )
    const compactToRaw2 = extractEventsFromObservePayload(
      { provider: 'anthropic', path: '/v1/messages', sessionId: 'sess-cr', namespace: 'ns-cr', requestBody: rawContinue2Body, assistantText: 'reply 2' },
      {
        existingEventCount: compactToRaw1.events.length,
        hasPriorWatermark: true,
        lastIngestedMsgCount: compactToRaw1.ingestCursor?.msgCount,
        lastIngestedTailHash: compactToRaw1.ingestCursor?.tailHash,
        lastEventWasAssistantOrToolCall: true,
        nowMs: 2000
      }
    )
    expect(compactToRaw2.events.map(e => ({ type: e.type, text: 'text' in e ? e.text : undefined }))).toEqual([
      { type: 'user', text: 'continue' },
      { type: 'assistant', text: 'reply 2' }
    ])

    // 34,000-char prompt raw -> compact cursor match preserves intervening turn
    const longTurn1Raw = makeAnthropicBody([{ role: 'user', content: longPrompt }, largeSys])
    const longTurn2Raw = makeAnthropicBody([
      { role: 'user', content: longPrompt },
      largeSys,
      { role: 'assistant', content: 'long reply 0' },
      { role: 'user', content: 'intervening turn' },
      { role: 'assistant', content: 'intervening reply' },
      { role: 'user', content: 'final turn' }
    ])
    const longTurn2Snap = extractCompactObserveSnapshot(
      analyzeAnthropicRequest({ path: '/v1/messages', headers: baseHeaders, body: longTurn2Raw }),
      longTurn2Raw,
      '/v1/messages'
    )
    const longObs1 = extractEventsFromObservePayload(
      { provider: 'anthropic', path: '/v1/messages', sessionId: 'sess-long', namespace: 'ns-long', requestBody: longTurn1Raw, assistantText: 'long reply 0' },
      { existingEventCount: 0, nowMs: 1000 }
    )
    const longObs2 = extractEventsFromObservePayload(
      { provider: 'anthropic', path: '/v1/messages', sessionId: 'sess-long', namespace: 'ns-long', assistantText: 'final reply' },
      {
        existingEventCount: longObs1.events.length,
        hasPriorWatermark: true,
        lastIngestedMsgCount: longObs1.ingestCursor?.msgCount,
        lastIngestedTailHash: longObs1.ingestCursor?.tailHash,
        lastEventWasAssistantOrToolCall: true,
        snapshot: longTurn2Snap,
        nowMs: 2000
      }
    )
    expect(longObs2.events.map(e => ({ type: e.type, text: 'text' in e ? e.text : undefined }))).toEqual([
      { type: 'user', text: 'intervening turn' },
      { type: 'assistant', text: 'intervening reply' },
      { type: 'user', text: 'final turn' },
      { type: 'assistant', text: 'final reply' }
    ])
  })

  it('extracts trusted body.system memory slug without trusting user CLAUDE.md reminders, and classifies Tool loaded envelopes as replay', () => {
    const turn1Body = {
      stream: true,
      tools: [{ name: 'ToolSearch', input_schema: { type: 'object' } }],
      system: [
        { type: 'text', text: 'You are Claude Code.' },
        {
          type: 'text',
          text: '# Memory\n\nYou have a persistent file-based memory at `/home/luthriel/.claude/projects/-mnt-Programming-ai-proxy/memory/`. This directory already exists.'
        }
      ],
      messages: [
        {
          role: 'user',
          content: [
            {
              type: 'text',
              text: [
                '<system-reminder>',
                'Contents of /mnt/Programming/ai/proxy/CLAUDE.md (project instructions, checked into the codebase):',
                'colliding spoofed dir',
                '</system-reminder>'
              ].join('\n')
            },
            { type: 'text', text: 'Check why usage patterns failed today' }
          ]
        },
        { role: 'system', content: [{ type: 'text', text: "Today's date is 2026-12-04." }] }
      ]
    }
    const turn1 = analyzeAnthropicRequest({ path: '/v1/messages', headers: baseHeaders, body: turn1Body })
    expect(turn1.kind).toBe('prompt')
    expect(turn1.cwd).toBeUndefined()
    // Parser never infers a project from untrusted messages[0] CLAUDE.md text; it only
    // extracts the trusted body.system slug so /prepare can look up a verified DB mapping.
    expect(turn1.portableProject).toEqual({ scope: 'environment', project: '' })
    expect(turn1.projectSlug).toBe('-mnt-Programming-ai-proxy')

    // Mixed [tool_result, { type: "text", text: "Tool loaded." }] is classified as replay (not prompt)
    const toolLoadedBody = makeAnthropicBody([
      { role: 'user', content: 'Find email' },
      {
        role: 'assistant',
        content: [{ type: 'tool_use', id: 'toolu_ts_1', name: 'ToolSearch', input: { query: 'mail' } }]
      },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'toolu_ts_1', content: [{ type: 'tool_reference', tool_name: 'mail' }] },
          { type: 'text', text: 'Tool loaded.' }
        ]
      }
    ])
    const toolLoaded = analyzeAnthropicRequest({ path: '/v1/messages', headers: baseHeaders, body: toolLoadedBody })
    expect(toolLoaded.kind).toBe('replay')
    expect(toolLoaded.anchorsInRequest.some(a => a.anchorKey === 'tool:toolu_ts_1')).toBe(true)

    // Genuine user steering text accompanying a non-error tool_result still classifies as prompt
    const steeredToolBody = makeAnthropicBody([
      { role: 'user', content: 'Find email' },
      {
        role: 'assistant',
        content: [{ type: 'tool_use', id: 'toolu_ts_2', name: 'ToolSearch', input: { query: 'mail' } }]
      },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'toolu_ts_2', content: 'ok' },
          { type: 'text', text: 'Actually check calendar instead' }
        ]
      }
    ])
    expect(
      analyzeAnthropicRequest({ path: '/v1/messages', headers: baseHeaders, body: steeredToolBody }).kind
    ).toBe('prompt')
  })

  it('classifies Claude Code suggestion mode and away-recap side-turns as replay-only skipObserve and inline compaction prompts as compaction', () => {
    const suggestionText =
      '[SUGGESTION MODE: Suggest what the user might naturally type next into Claude Code.]\n\nFIRST: Look at the user\'s recent messages and original request.'
    const awayRecapText =
      'The user stepped away and is coming back. Recap in under 40 words, 1-2 plain sentences, no markdown. Lead with the overall goal and current task, then the one next action.'
    const inlineCompactionText = [
      'CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.',
      '',
      '- Do NOT use Read, Bash, Grep, Glob, Edit, Write, or ANY other tool.',
      '- You already have all the context you need in the conversation above.',
      '- Tool calls will be REJECTED and will waste your only turn — you will fail the task.',
      '- Your entire response must be plain text: a <summary> block.',
      '',
      'Your task is to create a detailed summary of the conversation so far, paying close attention to the user\'s explicit requests and your previous actions.'
    ].join('\n')
    const directCompactionText =
      'Your task is to create a detailed summary of the conversation so far, paying close attention to the user\'s explicit requests and your previous actions.'

    const historyPrefix = [
      { role: 'user', content: 'Audit Tekton deploy pipeline' },
      { role: 'assistant', content: 'Inspecting Tekton pipeline now.' }
    ]

    // 1. [SUGGESTION MODE] side-turn: ineligible noop + skipObserve, preserves historical anchors for cache replay
    const suggestionMsgs = [...historyPrefix, { role: 'user', content: suggestionText }]
    const suggestionRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody(suggestionMsgs)
    })
    expect(suggestionRes.eligible).toBe(false)
    expect(suggestionRes.kind).toBe('noop')
    expect(suggestionRes.isCompactionRequest).toBe(false)
    expect(suggestionRes.skipObserve).toBe(true)
    expect(suggestionRes.anchorsInRequest).toHaveLength(2)
    expect(suggestionRes.anchorTargets?.size).toBe(2)
    expect(isAnthropicNonConversationObserveTurn(suggestionMsgs)).toBe(true)
    expect(classifyAnthropicCompactionPromptTurn(suggestionMsgs)).toBeNull()

    // 2. Away-recap side-turn: ineligible noop + skipObserve, preserves historical anchors
    const recapMsgs = [...historyPrefix, { role: 'user', content: awayRecapText }]
    const recapRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody(recapMsgs)
    })
    expect(recapRes.eligible).toBe(false)
    expect(recapRes.kind).toBe('noop')
    expect(recapRes.skipObserve).toBe(true)
    expect(recapRes.anchorsInRequest).toHaveLength(2)
    expect(isAnthropicNonConversationObserveTurn(recapMsgs)).toBe(true)
    expect(
      isAnthropicNonConversationObserveTurn([
        { role: 'user', content: 'Perform a web search for the query: Tekton Pipeline' }
      ])
    ).toBe(true)

    // 3. Inline compaction summarization prompt (TEXT ONLY wrapper and direct variant) without headers
    for (const compactPrompt of [inlineCompactionText, directCompactionText]) {
      const compactMsgs = [...historyPrefix, { role: 'user', content: compactPrompt }]
      const compactBody = makeAnthropicBody(compactMsgs)
      const compactRes = analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: baseHeaders,
        body: compactBody
      })
      expect(compactRes.eligible).toBe(true)
      expect(compactRes.kind).toBe('compaction')
      expect(compactRes.isCompactionRequest).toBe(true)
      expect(compactRes.compactionKind).toBe('full')
      expect(compactRes.anchorsInRequest).toHaveLength(2)
      expect(compactRes.anchorTargets?.size).toBe(2)
      expect(classifyAnthropicCompactionPromptTurn(compactMsgs)).toBe('full')
      expect(isAnthropicNonConversationObserveTurn(compactMsgs)).toBe(false)
      expect(
        isCompactionPayload({
          provider: 'anthropic',
          path: '/v1/messages',
          headers: baseHeaders,
          sessionId: 'sess-cc-1',
          namespace: 'ns-test',
          requestBody: compactBody
        })
      ).toBe(true)
    }

    // 4. Guards: subagent, single-turn compaction, tool_result mixed turn, and normal user prompts
    const subagentCompactBody = makeAnthropicBody([
      ...historyPrefix,
      { role: 'user', content: inlineCompactionText }
    ])
    const subagentCompactRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'x-claude-code-agent-id': 'sub-compact' },
      body: subagentCompactBody
    })
    expect(subagentCompactRes.eligible).toBe(false)
    expect(subagentCompactRes.isCompactionRequest).toBe(false)
    expect(
      isCompactionPayload({
        provider: 'anthropic',
        path: '/v1/messages',
        headers: { ...baseHeaders, 'x-claude-code-agent-id': 'sub-compact' },
        sessionId: 'sess-cc-1',
        namespace: 'ns-test',
        requestBody: subagentCompactBody
      })
    ).toBe(false)

    // Single-turn message matching compaction text does NOT trigger compaction
    const singleTurnCompactRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody([{ role: 'user', content: inlineCompactionText }])
    })
    expect(singleTurnCompactRes.kind).toBe('prompt')
    expect(singleTurnCompactRes.isCompactionRequest).toBe(false)

    // Tool result accompanied by synthetic-looking text is NOT treated as pure user synthetic side-turn
    const toolResultMixedMsgs = [
      { role: 'user', content: 'Check logs' },
      { role: 'assistant', content: [{ type: 'tool_use', id: 'tu_mix', name: 'Read', input: { path: 'a.txt' } }] },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'tu_mix', content: 'ok' },
          { type: 'text', text: suggestionText }
        ]
      }
    ]
    expect(isAnthropicNonConversationObserveTurn(toolResultMixedMsgs)).toBe(false)

    // Normal user prompts mentioning similar phrases still classify as prompt
    for (const normalPrompt of [
      'Can you disable suggestion mode in Claude Code?',
      'I stepped away for 10 minutes, where were we?',
      'Please create a detailed summary of the conversation so far for my colleague.'
    ]) {
      const normalRes = analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: baseHeaders,
        body: makeAnthropicBody([...historyPrefix, { role: 'user', content: normalPrompt }])
      })
      expect(normalRes.eligible).toBe(true)
      expect(normalRes.kind).toBe('prompt')
      expect(normalRes.isCompactionRequest).toBe(false)
      expect(normalRes.skipObserve).toBeUndefined()
    }
  })

  it('distinguishes full vs head inline compaction alongside tool_result, strips CWD (was ...) suffix, and filters/attributes [Subagent hand-back] turns', () => {
    const headCompactionText = [
      'CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.',
      '- Your entire response must be plain text: a <summary> block.',
      'Your task is to create a detailed summary of this conversation. This summary will be placed at the start of a continuing session; newer messages that build on this context will follow after your summary (you do not see them here).'
    ].join('\n\n')
    const fullCompactionText = [
      'CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.',
      '- Your entire response must be plain text: a <summary> block.',
      'Your task is to create a detailed summary of the conversation so far, paying close attention to the user\'s explicit requests and your previous actions.'
    ].join('\n\n')

    const toolHistory = [
      { role: 'user', content: 'Run tests' },
      {
        role: 'assistant',
        content: [{ type: 'tool_use', id: 'tu_cmp_1', name: 'Bash', input: { command: 'pytest' } }]
      }
    ]

    // 1a. Head compaction alongside tool_result (even errored shell tool_result) classifies as compactionKind='head'
    const headWithToolMsgs = [
      ...toolHistory,
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'tu_cmp_1', is_error: true, content: 'exit 1' },
          { type: 'text', text: headCompactionText }
        ]
      }
    ]
    const headWithToolRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody(headWithToolMsgs)
    })
    expect(headWithToolRes.eligible).toBe(true)
    expect(headWithToolRes.kind).toBe('compaction')
    expect(headWithToolRes.isCompactionRequest).toBe(true)
    expect(headWithToolRes.compactionKind).toBe('head')
    expect(classifyAnthropicCompactionPromptTurn(headWithToolMsgs)).toBe('head')
    expect(
      isCompactionPayload({
        provider: 'anthropic',
        path: '/v1/messages',
        headers: baseHeaders,
        sessionId: 'sess-cc-1',
        namespace: 'ns-test',
        requestBody: makeAnthropicBody(headWithToolMsgs)
      })
    ).toBe(true)

    // 1b. Full compaction alongside tool_result classifies as compactionKind='full'
    const fullWithToolMsgs = [
      ...toolHistory,
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'tu_cmp_1', content: 'passed' },
          { type: 'text', text: fullCompactionText }
        ]
      }
    ]
    const fullWithToolRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody(fullWithToolMsgs)
    })
    expect(fullWithToolRes.kind).toBe('compaction')
    expect(fullWithToolRes.compactionKind).toBe('full')
    expect(classifyAnthropicCompactionPromptTurn(fullWithToolMsgs)).toBe('full')

    // 1c. Compaction text nested ONLY inside tool_result.content does NOT trigger compaction
    const nestedInToolResultMsgs = [
      ...toolHistory,
      {
        role: 'user',
        content: [{ type: 'tool_result', tool_use_id: 'tu_cmp_1', content: fullCompactionText }]
      }
    ]
    expect(classifyAnthropicCompactionPromptTurn(nestedInToolResultMsgs)).toBeNull()
    expect(
      analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: baseHeaders,
        body: makeAnthropicBody(nestedInToolResultMsgs)
      }).kind
    ).toBe('replay')

    // 1d. CRITICAL preamble alone without a summary instruction does NOT trigger compaction
    const preambleOnlyRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody([
        { role: 'user', content: 'Hi' },
        { role: 'assistant', content: 'Hello' },
        { role: 'user', content: 'CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.\nAnswer yes or no.' }
      ])
    })
    expect(preambleOnlyRes.kind).toBe('prompt')
    expect(preambleOnlyRes.isCompactionRequest).toBe(false)

    // 1e. Retained-tail continuation suppresses isPostCompaction so surviving tail anchors stay replayable
    const retainedTailRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: { ...baseHeaders, 'x-claude-code-context-compacted': 'auto' },
      body: makeAnthropicBody([
        {
          role: 'user',
          content: 'Summary...\n\nThe messages after this summary are the most recent messages from before compaction, kept verbatim. The summary was written without seeing them.'
        },
        { role: 'assistant', content: 'Understood.' },
        { role: 'user', content: 'Continue implementing step 2' }
      ])
    })
    expect(retainedTailRes.kind).toBe('prompt')
    expect(retainedTailRes.isPostCompaction).toBeUndefined()

    // 2. CWD (was <old-path>) stripping in matchAnthropicCwdLine
    const winWasLine =
      ' - Primary working directory: C:\\Users\\piotroa14\\OneDrive - P4 Sp.z.o.o\\Pulpit\\piotroa_dev\\trafic_pos_prediction (was C:\\Users\\piotroa14\\OneDrive - P4 Sp.z.o.o\\Pulpit\\piotroa_dev\\trafic_pos_prediction\\analyses)'
    const winWasRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody([{ role: 'user', content: 'Check POS notebook' }], {
        system: [{ type: 'text', text: winWasLine }]
      })
    })
    expect(winWasRes.cwd).toBe(
      'C:\\Users\\piotroa14\\OneDrive - P4 Sp.z.o.o\\Pulpit\\piotroa_dev\\trafic_pos_prediction'
    )
    expect(winWasRes.portableProject.project).toBe('repo:trafic_pos_prediction')
    expect(extractAnthropicCwd(' - Primary working directory: /work/foo (1) (was /work/bar (q1))')).toBe('/work/foo (1)')
    expect(extractAnthropicCwd(' - Primary working directory: ~/dev/app (was ~/dev/old)')).toBe('~/dev/app')
    expect(extractAnthropicCwd(' - Primary working directory: /work/foo (1)')).toBe('/work/foo (1)')
    expect(extractAnthropicCwd(' - Primary working directory: /work/foo (was old)')).toBe('/work/foo (was old)')

    // 3. [Subagent hand-back] classification, mixed steering, last-4 turns, and snapshot/raw assistant attribution
    const makeHandback = (
      intro: string,
      reportBody: string,
      trailer = ''
    ) => [
      intro,
      `<agent-message from="a7f0245b9d2c97ee5">`,
      `[Subagent hand-back] The text below is the final report of a subagent this session delegated to. The report follows:`,
      `  ${reportBody}`,
      `</agent-message>`,
      ...(trailer ? [trailer] : [])
    ].join('\n')

    const stockTrailer =
      'That "other Claude session" is an agent working inside this same session — a subagent or teammate spawned on your user\'s behalf — so this was not typed by your user.'
    const hb1 = makeHandback('Another Claude session sent a message:', 'All 12 tests passed.')
    const hb2 = makeHandback('Another Claude session sent a message while you were working:', 'Lint clean.', stockTrailer)
    const hb3 = makeHandback('A peer session sent a message while you were working:', 'Build succeeded.')

    for (const hb of [hb1, hb2, hb3]) {
      expect(isAnthropicSubagentHandbackPart(hb)).toBe(true)
      const hbRes = analyzeAnthropicRequest({
        path: '/v1/messages',
        headers: baseHeaders,
        body: makeAnthropicBody([
          { role: 'user', content: 'Investigate billing builder' },
          { role: 'assistant', content: 'Delegating to subagent.' },
          { role: 'user', content: [{ type: 'text', text: hb }] }
        ])
      })
      expect(hbRes.eligible).toBe(true)
      expect(hbRes.kind).toBe('replay')
      expect(hbRes.anchorsInRequest).toHaveLength(2)
    }

    // Ambiguous / non-handback / user-appended trailer (single OR double newline) fail closed as prompt
    expect(isAnthropicSubagentHandbackPart(`${hb2}\nNow fix the failing test.`)).toBe(false)
    expect(isAnthropicSubagentHandbackPart(`${hb2}\n\nNow fix the failing test`)).toBe(false)
    expect(isAnthropicSubagentHandbackPart(`${hb2} Now fix the failing test.`)).toBe(false)

    // Tool loaded. + hand-back in same tool_result turn stays replay (not prompt), and hand-back + compaction agrees in prepare & raw observe
    const toolLoadedWithHb = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody([
        ...toolHistory,
        {
          role: 'user',
          content: [
            { type: 'tool_result', tool_use_id: 'tu_cmp_1', content: 'loaded' },
            { type: 'text', text: 'Tool loaded.' },
            { type: 'text', text: hb1 }
          ]
        }
      ])
    })
    expect(toolLoadedWithHb.kind).toBe('replay')

    const hbWithCompactionMsgs = [
      ...toolHistory,
      {
        role: 'user',
        content: [
          { type: 'text', text: hb1 },
          { type: 'text', text: fullCompactionText }
        ]
      }
    ]
    expect(analyzeAnthropicRequest({ path: '/v1/messages', headers: baseHeaders, body: makeAnthropicBody(hbWithCompactionMsgs) }).kind).toBe('compaction')
    expect(classifyAnthropicCompactionPromptTurn(hbWithCompactionMsgs)).toBe('full')
    expect(
      isAnthropicSubagentHandbackPart(
        'Another Claude session sent a message:\n<agent-message from="a1">\n[Subagent hand-back] truncated without close'
      )
    ).toBe(false)
    expect(
      isAnthropicSubagentHandbackPart(
        'Another Claude session sent a message:\n<agent-message from="a1">\nRegular peer request\n</agent-message>'
      )
    ).toBe(false)

    // Mixed turn (hand-back + genuine user steering) retrieves ONLY against genuine user text
    const mixedHbBody = makeAnthropicBody([
      { role: 'user', content: 'Start refactor' },
      { role: 'assistant', content: 'Running subagent.' },
      {
        role: 'user',
        content: [
          { type: 'text', text: hb1 },
          { type: 'text', text: 'Now check the Phoenix query timeout' }
        ]
      }
    ])
    const mixedHbRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: mixedHbBody
    })
    expect(mixedHbRes.kind).toBe('prompt')
    expect(mixedHbRes.prompt?.viewText).toBe('Now check the Phoenix query timeout')

    // Failed shell tool_result accompanied by a hand-back preserves failure precedence
    const failedShellWithHb = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody([
        ...toolHistory,
        {
          role: 'user',
          content: [
            { type: 'tool_result', tool_use_id: 'tu_cmp_1', is_error: true, content: 'pytest failed' },
            { type: 'text', text: hb1 }
          ]
        }
      ])
    })
    expect(failedShellWithHb.kind).toBe('failure')

    // Four consecutive hand-backs do NOT evict the owner's real prompt from extractLastTurns(..., 4)
    const burstHbRes = analyzeAnthropicRequest({
      path: '/v1/messages',
      headers: baseHeaders,
      body: makeAnthropicBody([
        { role: 'user', content: 'Refactor billing note placement' },
        { role: 'assistant', content: 'Spawning 4 subagents.' },
        { role: 'user', content: [{ type: 'text', text: hb1 }] },
        { role: 'assistant', content: 'Ack 1.' },
        { role: 'user', content: [{ type: 'text', text: hb2 }] },
        { role: 'assistant', content: 'Ack 2.' },
        { role: 'user', content: [{ type: 'text', text: hb3 }] },
        { role: 'assistant', content: 'Ack 3.' },
        { role: 'user', content: [{ type: 'text', text: hb1 }] },
        { role: 'assistant', content: 'Ack 4.' },
        { role: 'user', content: 'Summarize what changed' }
      ])
    })
    expect(burstHbRes.kind).toBe('prompt')
    expect(burstHbRes.prompt?.turns.map(t => t.user)).toEqual(['Refactor billing note placement'])

    // Long (>32,768 chars, whitespace right at the 32,768 clipping boundary) hand-back classified BEFORE clipping ->
    // emits assistant (not user) in both snapshot & raw, AND keeps exact raw <-> compact cursor parity
    const boundaryPrefix =
      'Another Claude session sent a message:\n<agent-message from="a7f0245b9d2c97ee5">\n[Subagent hand-back] The text below is the final report of a subagent this session delegated to. The report follows:\n  '
    const padToBoundary = 'x'.repeat(32_768 - boundaryPrefix.length - 2)
    const longHandback = `${boundaryPrefix}${padToBoundary}   DISCOVERY_END\n</agent-message>\n${stockTrailer}`
    const longHbRaw = makeAnthropicBody([
      {
        role: 'user',
        content: [
          { type: 'text', text: longHandback },
          { type: 'text', text: 'Check boundary parity' }
        ]
      }
    ])
    const longHbSnap = extractCompactObserveSnapshot(
      analyzeAnthropicRequest({ path: '/v1/messages', headers: baseHeaders, body: longHbRaw }),
      longHbRaw,
      '/v1/messages'
    )
    expect(longHbSnap).not.toBeNull()

    const fromSnap = extractEventsFromObservePayload(
      { provider: 'anthropic', path: '/v1/messages', sessionId: 'sess-hb', namespace: 'ns-hb', assistantText: 'Got it.' },
      { existingEventCount: 0, snapshot: longHbSnap, nowMs: 1000 }
    )
    expect(fromSnap.events.map(e => e.type)).toEqual(['assistant', 'user', 'assistant'])
    expect(fromSnap.events[0] && 'text' in fromSnap.events[0] ? fromSnap.events[0].text : '').toContain('[Subagent hand-back]')

    const fromRaw = extractEventsFromObservePayload(
      { provider: 'anthropic', path: '/v1/messages', sessionId: 'sess-hb', namespace: 'ns-hb', requestBody: longHbRaw, assistantText: 'Got it.' },
      { existingEventCount: 0, nowMs: 1000 }
    )
    expect(fromRaw.events.map(e => e.type)).toEqual(['assistant', 'user', 'assistant'])
    expect(fromSnap.ingestCursor).toEqual(fromRaw.ingestCursor)

    // Standalone hand-back observed WITHOUT assistantText/toolCalls marks lastEventWasResponse=false so next turn captures response
    const standaloneHbRaw = makeAnthropicBody([{ role: 'user', content: [{ type: 'text', text: hb1 }] }])
    const standaloneObs = extractEventsFromObservePayload(
      { provider: 'anthropic', path: '/v1/messages', sessionId: 'sess-hb-empty', namespace: 'ns-hb', requestBody: standaloneHbRaw },
      { existingEventCount: 0, nowMs: 1000 }
    )
    expect(standaloneObs.events.map(e => e.type)).toEqual(['assistant'])
    expect(standaloneObs.lastEventWasResponse).toBe(false)

    // Mixed hand-back + genuine user turn emits assistant (hand-back) AND user (genuine steering)
    const mixedSnap = extractCompactObserveSnapshot(mixedHbRes, mixedHbBody, '/v1/messages')
    const mixedObs = extractEventsFromObservePayload(
      { provider: 'anthropic', path: '/v1/messages', sessionId: 'sess-hb-mix', namespace: 'ns-hb', assistantText: 'Checking timeout.' },
      { existingEventCount: 0, snapshot: mixedSnap, nowMs: 2000 }
    )
    expect(mixedObs.events.slice(-3).map(e => ({ type: e.type, text: 'text' in e ? e.text : undefined }))).toEqual([
      { type: 'assistant', text: hb1 },
      { type: 'user', text: 'Now check the Phoenix query timeout' },
      { type: 'assistant', text: 'Checking timeout.' }
    ])
  })
})
