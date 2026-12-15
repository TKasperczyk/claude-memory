import { describe, expect, it } from 'vitest'
import {
  TASK_NOTIFICATION_PREFIX,
  extractFailureSignature,
  extractRecordFailureNeedle,
  isProvenTaskNotificationQueuedAttachment,
  isProvenTaskNotificationUserEntry,
  isTrailingBookkeepingEntry,
  isTrivialPrompt,
  lookupFailureMemoriesCore,
  normalizeFailureText,
  type ErrorRecord,
  type HybridSearchResult,
  type MemoryStore,
  type WarningRecord
} from '../src/index.js'

describe('Stage-0 gating & provenance predicates', () => {
  it('filters trivial confirmations, empty prompts, image placeholders, and bare slash commands', () => {
    expect(isTrivialPrompt('')).toBe(true)
    expect(isTrivialPrompt('   ')).toBe(true)
    expect(isTrivialPrompt('ok go ahead')).toBe(true)
    expect(isTrivialPrompt('looks good, option 2')).toBe(true)
    expect(isTrivialPrompt('[Image #1] [Image #2]')).toBe(true)
    expect(isTrivialPrompt('/help')).toBe(true)
  })

  it('preserves prompts containing code, paths, URLs, flags, or technical queries', () => {
    expect(isTrivialPrompt('fix `src/lib/retrieval.ts`')).toBe(false)
    expect(isTrivialPrompt('check https://127.0.0.1:1234/v1')).toBe(false)
    expect(isTrivialPrompt('run pnpm test --run')).toBe(false)
    expect(isTrivialPrompt('why does LanceDB fail on lock contention?')).toBe(false)
  })

  it('verifies task-notification transcript provenance predicates', () => {
    const prompt = `${TASK_NOTIFICATION_PREFIX}done</task-notification>`
    expect(
      isProvenTaskNotificationUserEntry(
        {
          type: 'user',
          isSidechain: false,
          isMeta: false,
          origin: { kind: 'task-notification' },
          promptSource: 'system',
          message: { role: 'user', content: prompt }
        },
        prompt
      )
    ).toBe(true)

    expect(
      isProvenTaskNotificationQueuedAttachment(
        {
          type: 'attachment',
          attachment: {
            type: 'queued_command',
            commandMode: 'task-notification',
            origin: { kind: 'task-notification' },
            humanTurn: false,
            prompt
          }
        },
        prompt
      )
    ).toBe(true)

    expect(isTrailingBookkeepingEntry({ type: 'queue-operation' })).toBe(true)
    expect(isTrailingBookkeepingEntry({ type: 'attachment', attachment: { type: 'queued_command' } })).toBe(false)
  })
})

describe('failure lookup core', () => {
  it('extracts failure signatures and skips benign non-technical failures', () => {
    expect(
      extractFailureSignature({
        tool_name: 'Bash',
        tool_input: { command: 'rm -rf dist' },
        error: 'Permission for this command was denied'
      })
    ).toBeNull()

    const sig = extractFailureSignature({
      tool_name: 'Bash',
      tool_input: { command: 'sqlite3 /tmp/app.db "SELECT 1"' },
      error: 'Error: SQLITE_BUSY database is locked'
    })
    expect(sig).not.toBeNull()
    expect(sig?.errorCodes.has('sqlite_busy')).toBe(true)
    expect(sig?.distinctiveTokens.has('locked')).toBe(true)

    // Uppercase English words starting with E must not be misclassified as high-signal error codes
    const wordSig = extractFailureSignature({
      tool_name: 'Bash',
      tool_input: { command: 'bun test' },
      error: 'ERROR: EMPTY EVENT EXACT EXPECT failed'
    })
    expect(wordSig?.errorCodes.size).toBe(0)
  })

  it('matches exact normalized error recurrences while rejecting cross-identifier false positives, warnings, short errors, and self-session echoes', async () => {
    const recMatched: ErrorRecord = {
      id: 'err-sqlite-busy',
      type: 'error',
      errorText: 'SQLITE_BUSY: database is locked during migration',
      resolution: 'Enable WAL mode and retry with busy_timeout=5000',
      project: '/workspace/app',
      scope: 'project',
      context: {}
    }
    const recSuppressed: ErrorRecord = {
      ...recMatched,
      id: 'err-suppressed'
    }
    const recSelfSession: ErrorRecord = {
      ...recMatched,
      id: 'err-self-session',
      sourceSessionId: 'sess-current'
    }
    const recShort: ErrorRecord = {
      id: 'err-short',
      type: 'error',
      errorText: 'SESSION ERR: 415',
      resolution: 'too short',
      project: '/workspace/app',
      scope: 'project',
      context: {}
    }
    const recWarning: WarningRecord = {
      id: 'warn-sqlite',
      type: 'warning',
      avoid: 'SQLITE_BUSY: database is locked during migration',
      useInstead: 'WAL mode',
      reason: 'warning should not inject on failure channel',
      severity: 'warning',
      project: '/workspace/app',
      scope: 'project'
    }

    const fakeHits: HybridSearchResult[] = [
      { record: recMatched, score: 2.0, similarity: 0, keywordMatch: true, bm25Score: 3.2 },
      { record: recSuppressed, score: 2.5, similarity: 0, keywordMatch: true, bm25Score: 4.5 },
      { record: recSelfSession, score: 2.4, similarity: 0, keywordMatch: true, bm25Score: 4.4 },
      { record: recShort, score: 2.3, similarity: 0, keywordMatch: true, bm25Score: 4.3 },
      { record: recWarning, score: 2.6, similarity: 0, keywordMatch: true, bm25Score: 4.6 }
    ]

    const store = {
      bm25Search: async () => fakeHits
    } as unknown as MemoryStore

    const result = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: { command: 'sqlite3 app.db' },
          error: 'Exit code 1\nSQLITE_BUSY: database is locked during migration\nSESSION ERR: 415'
        },
        project: '/workspace/app',
        suppressedIds: new Set(['err-suppressed']),
        currentSessionId: 'sess-current'
      },
      store,
      { now: () => 1000 }
    )

    expect(result.records.map(r => r.id)).toEqual(['err-sqlite-busy'])
    expect(result.context).toContain('<known-failure-matches>')
    expect(result.context).toContain('WAL mode')
    expect(result.durationMs).toBe(0)

    // Stripped path:line:col matches same TS2304 identifier at a new file/line, NOT a different identifier
    const tsHtmlRec: ErrorRecord = {
      id: 'err-ts-html',
      type: 'error',
      errorText: "tests/dashboard-modules.test.ts:2413:69 - error TS2304: Cannot find name 'HTMLElement'.",
      resolution: 'Type DOM handles as any',
      project: '/workspace/app',
      scope: 'project',
      context: {}
    }
    expect(extractRecordFailureNeedle(tsHtmlRec)).toBe("error ts#: cannot find name 'htmlelement'.")
    const tsStore = {
      bm25Search: async () => [{ record: tsHtmlRec, score: 3.0, similarity: 0, keywordMatch: true, bm25Score: 3.0 }]
    } as unknown as MemoryStore

    const tsWrongIdent = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: { command: 'bunx tsc --noEmit' },
          error: "src/memory-bridge.ts:902:17 - error TS2304: Cannot find name 'timeoutSignal'."
        },
        project: '/workspace/app'
      },
      tsStore
    )
    expect(tsWrongIdent.records).toEqual([])

    const tsSameIdent = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: { command: 'bunx tsc --noEmit' },
          error: "tests/other.test.ts:44:9 - error TS2304: Cannot find name 'HTMLElement'."
        },
        project: '/workspace/app'
      },
      tsStore
    )
    expect(tsSameIdent.records.map(r => r.id)).toEqual(['err-ts-html'])

    // Generic bun assertion header includes Expected/Received lines so unrelated assertions do not match
    const bwrapRec: ErrorRecord = {
      id: 'err-bwrap',
      type: 'error',
      errorText: 'error: expect(received).toBe(expected)\n\nExpected: "bwrap"\nReceived: "process-only"',
      resolution: 'Pass PYTHON_FILTER_BIN=/usr/bin/python3',
      project: '/workspace/app',
      scope: 'project',
      context: {}
    }
    const bwrapStore = {
      bm25Search: async () => [{ record: bwrapRec, score: 3.0, similarity: 0, keywordMatch: true, bm25Score: 3.0 }]
    } as unknown as MemoryStore

    const otherAssert = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: { command: 'bun test' },
          error: 'error: expect(received).toBe(expected)\n\nExpected: "session-1"\nReceived: "session-2"'
        },
        project: '/workspace/app'
      },
      bwrapStore
    )
    expect(otherAssert.records).toEqual([])

    const sameAssert = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: { command: 'bun test' },
          error: 'error: expect(received).toBe(expected)\n\nExpected: "bwrap"\nReceived: "process-only"'
        },
        project: '/workspace/app'
      },
      bwrapStore
    )
    expect(sameAssert.records.map(r => r.id)).toEqual(['err-bwrap'])

    // Codex JSON `output` envelope unwraps quotes/newlines so genuine multiline recurrences match
    const codexOutputEnvelope = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'shell_command',
          tool_input: { command: 'bun test' },
          error: JSON.stringify({
            exit_code: 1,
            output: 'error: expect(received).toBe(expected)\n\nExpected: "bwrap"\nReceived: "process-only"'
          })
        },
        project: '/workspace/app'
      },
      bwrapStore
    )
    expect(codexOutputEnvelope.records.map(r => r.id)).toEqual(['err-bwrap'])

    // Multiline HTTP JSON error envelope preserves status code and requires inner error fields
    const http400Rec: ErrorRecord = {
      id: 'err-http-400',
      type: 'error',
      errorText: 'Codex proxy returned HTTP 400: {\n  "error": {\n    "code": "unsupported_value",\n    "message": "Unsupported value: \'none\'"\n  }\n}',
      resolution: 'Use low reasoning effort instead of none',
      project: '',
      scope: 'global',
      context: {}
    }
    const httpStore = {
      bm25Search: async () => [{ record: http400Rec, score: 3.0, similarity: 0, keywordMatch: true, bm25Score: 3.0 }]
    } as unknown as MemoryStore

    const http429Res = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: { command: 'curl proxy' },
          error: 'Codex proxy returned HTTP 429: {\n  "error": {\n    "code": "rate_limit_exceeded"\n  }\n}'
        },
        project: '/workspace/app'
      },
      httpStore
    )
    expect(http429Res.records).toEqual([])

    const http400OtherRes = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: { command: 'curl proxy' },
          error: 'Codex proxy returned HTTP 400: {\n  "error": {\n    "code": "context_length_exceeded"\n  }\n}'
        },
        project: '/workspace/app'
      },
      httpStore
    )
    expect(http400OtherRes.records).toEqual([])

    const http400SameRes = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: { command: 'curl proxy' },
          error: 'Codex proxy returned HTTP 400: {\n  "error": {\n    "code": "unsupported_value",\n    "message": "Unsupported value: \'none\'"\n  }\n}'
        },
        project: '/workspace/app'
      },
      httpStore
    )
    expect(http400SameRes.records.map(r => r.id)).toEqual(['err-http-400'])

    // Digit, UUID, hex, and /tmp random-suffix masking normalizes cleanly
    expect(
      normalizeFailureText('Failed in /tmp/varde-agy-probe-10rrfktb at 0x1a2b (id 550e8400-e29b-41d4-a716-446655440000)')
    ).toBe('failed in /tmp/varde-agy-probe-# at # (id #)')
  })

  const makeSingleHitStore = (record: ErrorRecord): MemoryStore => ({
    bm25Search: async () => [{ record, score: 3.0, similarity: 0, keywordMatch: true, bm25Score: 3.0 }]
  }) as unknown as MemoryStore

  it('preserves mixed HTTP, IPv4, and IPv6 literals in textual order without stripping leading IP:port prefixes', async () => {
    expect(normalizeFailureText('10.0.0.1:8080 returned HTTP Error 403: Forbidden')).toBe(
      '10.0.0.1:8080 returned http error 403: forbidden'
    )
    expect(normalizeFailureText('127.0.0.1:5432: connection refused')).toBe(
      '127.0.0.1:5432: connection refused'
    )
    expect(normalizeFailureText('connect ECONNREFUSED [::1]:8080 after retry')).toBe(
      'connect econnrefused [::1]:8080 after retry'
    )

    // Case-insensitive HTTP Status / HTTP/1.1 detection yields non-null failure signature
    const sig503 = extractFailureSignature({
      tool_name: 'Bash',
      tool_input: { command: 'curl https://svc.example.test/health' },
      error: 'HTTP Status 503: Service Unavailable'
    })
    expect(sig503?.errorCodes.has('http status 503')).toBe(true)

    const sigHttp11 = extractFailureSignature({
      tool_name: 'Bash',
      tool_input: { command: 'curl -i https://svc.example.test' },
      error: 'HTTP/1.1 503 Service Unavailable'
    })
    expect(sigHttp11?.errorCodes.has('http/1.1 503')).toBe(true)

    // Boundary check: 127.0.0.1:80 must NOT match 127.0.0.1:8080
    const port80Rec: ErrorRecord = {
      id: 'err-port-80',
      type: 'error',
      errorText: 'connect ECONNREFUSED 127.0.0.1:80',
      resolution: 'Start nginx on port 80',
      scope: 'environment',
      project: '',
      context: {}
    }
    const port8080Res = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: { command: 'curl http://127.0.0.1:8080' },
          error: 'connect ECONNREFUSED 127.0.0.1:8080'
        },
        project: 'repo:app'
      },
      makeSingleHitStore(port80Rec)
    )
    expect(port8080Res.records).toEqual([])
  })

  it('skips generic traceback headers and trailing stdout while preserving concrete Java/.NET exception lines', async () => {
    const bareTbRec: ErrorRecord = {
      id: 'err-bare-tb',
      type: 'error',
      errorText: 'Traceback (most recent call last):\n  File "app.py", line 10, in main\n    raise RuntimeError()',
      resolution: 'Check config',
      scope: 'global',
      project: '',
      context: {}
    }
    expect(extractRecordFailureNeedle(bareTbRec)).toBe('')

    // Frame-first record with no concrete exception returns empty needle
    const frameFirstRec: ErrorRecord = {
      id: 'err-frame-first',
      type: 'error',
      errorText: '  File "app.py", line 10, in main\n    x = 1',
      resolution: 'Check app.py',
      scope: 'global',
      project: '',
      context: {}
    }
    expect(extractRecordFailureNeedle(frameFirstRec)).toBe('')

    // Traceback followed by unrelated trailing stdout selects the concrete exception line, not stdout
    const trailingStdoutRec: ErrorRecord = {
      id: 'err-key-tb',
      type: 'error',
      errorText: "Traceback (most recent call last):\n  File \"app.py\", line 10, in main\n    return cfg['api_key']\nKeyError: 'missing_api_key_value'\nCleaning up temporary directory...",
      resolution: 'Populate api_key in env',
      scope: 'global',
      project: '',
      context: {}
    }
    expect(extractRecordFailureNeedle(trailingStdoutRec)).toBe("keyerror: 'missing_api_key_value'")

    const valueErrRes = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: { command: 'python3 run.py' },
          error: 'Traceback (most recent call last):\n  File "other.py", line 5, in run\n    int("abc")\nValueError: invalid literal'
        },
        project: 'repo:other'
      },
      makeSingleHitStore(trailingStdoutRec)
    )
    expect(valueErrRes.records).toEqual([])

    // Concrete Java and .NET exception lines on line 1 are preserved, not discarded
    const javaRec: ErrorRecord = {
      id: 'err-java',
      type: 'error',
      errorText: 'Exception in thread "main" java.lang.IllegalStateException: Pool is closed\n\tat com.app.Main.run(Main.java:42)',
      resolution: 'Reuse open pool instance',
      scope: 'global',
      project: '',
      context: {}
    }
    expect(extractRecordFailureNeedle(javaRec)).toBe('exception in thread "main" java.lang.illegalstateexception: pool is closed')

    const dotnetRec: ErrorRecord = {
      id: 'err-dotnet',
      type: 'error',
      errorText: 'Unhandled exception. System.ArgumentException: Connection string missing\n   at App.Program.Main()',
      resolution: 'Set ConnectionStrings__Default',
      scope: 'global',
      project: '',
      context: {}
    }
    expect(extractRecordFailureNeedle(dotnetRec)).toBe('unhandled exception. system.argumentexception: connection string missing')
  })

  it('enforces bounded host corroboration across multiline heredocs and query URLs', async () => {
    const api403Rec: ErrorRecord = {
      id: 'err-api-403',
      type: 'error',
      errorText: 'urllib.error.HTTPError: HTTP Error 403: Forbidden',
      resolution: 'Query the API with Node fetch instead of Python urllib',
      scope: 'global',
      project: '',
      context: { file: 'https://api.example.test?q=version', tool: 'python3 urllib' }
    }
    const store = makeSingleHitStore(api403Rec)

    // Unrelated host AND suffix-overlapping host (partner-api.example.test) are both rejected
    for (const host of ['persistent.other.test', 'partner-api.example.test']) {
      const res = await lookupFailureMemoriesCore(
        {
          payload: {
            tool_name: 'Bash',
            tool_input: {
              command: `python3 - <<'EOF'\nimport urllib.request\nurl = 'https://${host}/asset.dmg'\nurllib.request.urlopen(url)\nEOF`
            },
            error: 'Traceback (most recent call last):\n  File "<stdin>", line 4, in <module>\nurllib.error.HTTPError: HTTP Error 403: Forbidden'
          },
          project: 'repo:jarvis-arc'
        },
        store
      )
      expect(res.records).toEqual([])
      expect(res.signature?.errorText).toContain('HTTP Error 403')
    }

    // Wrong HTTP status on the same host is rejected
    const wrongStatus = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: {
            command: "python3 - <<'EOF'\nurl = 'https://api.example.test/v2/search/foo'\nEOF"
          },
          error: 'Traceback (most recent call last):\n  File "<stdin>", line 4, in <module>\nurllib.error.HTTPError: HTTP Error 401: Forbidden'
        },
        project: 'repo:jarvis-arc'
      },
      store
    )
    expect(wrongStatus.records).toEqual([])

    // Exact host on line 4 of heredoc + matching 403 matches
    const matched = await lookupFailureMemoriesCore(
      {
        payload: {
          tool_name: 'Bash',
          tool_input: {
            command: "python3 - <<'EOF'\nimport urllib.request\nurl = 'https://api.example.test/v2/search/foo'\nurllib.request.urlopen(url)\nEOF"
          },
          error: 'Traceback (most recent call last):\n  File "<stdin>", line 4, in <module>\nurllib.error.HTTPError: HTTP Error 403: Forbidden'
        },
        project: 'repo:jarvis-arc'
      },
      store
    )
    expect(matched.records.map(r => r.id)).toEqual(['err-api-403'])
  })

  it('preserves distinct IPv4:port endpoints and enforces bounded tool corroboration without breaking self-identifying entities', async () => {
    const vpnRec: ErrorRecord = {
      id: 'err-vpn-timeout',
      type: 'error',
      errorText: 'TCP: connect to [AF_INET]195.225.36.3:1194 failed: Connection timed out',
      resolution: 'Restart openvpn-client',
      scope: 'environment',
      project: '',
      context: { tool: 'openvpn' }
    }
    const vpnStore = makeSingleHitStore(vpnRec)
    expect(
      (await lookupFailureMemoriesCore(
        {
          payload: {
            tool_name: 'Bash',
            tool_input: { command: 'journalctl -u db' },
            error: 'TCP: connect to [AF_INET]10.0.0.5:5432 failed: Connection timed out'
          },
          project: 'repo:app'
        },
        vpnStore
      )).records
    ).toEqual([])
    expect(
      (await lookupFailureMemoriesCore(
        {
          payload: {
            tool_name: 'Bash',
            tool_input: { command: 'journalctl -u vpn-check' },
            error: 'TCP: connect to [AF_INET]195.225.36.3:1194 failed: Connection timed out'
          },
          project: 'repo:app'
        },
        vpnStore
      )).records.map(r => r.id)
    ).toEqual(['err-vpn-timeout'])

    // Tool anchor 'adb' must NOT match substring inside 'readback.py'
    const adbRec: ErrorRecord = {
      id: 'err-adb',
      type: 'error',
      errorText: 'error: device unauthorized during shell attach',
      resolution: 'Accept USB debugging prompt on device',
      scope: 'global',
      project: '',
      context: { tool: 'adb' }
    }
    const adbStore = makeSingleHitStore(adbRec)
    expect(
      (await lookupFailureMemoriesCore(
        {
          payload: {
            tool_name: 'Bash',
            tool_input: { command: 'python3 readback.py' },
            error: 'error: device unauthorized during shell attach'
          },
          project: 'repo:app'
        },
        adbStore
      )).records
    ).toEqual([])
    expect(
      (await lookupFailureMemoriesCore(
        {
          payload: {
            tool_name: 'Bash',
            tool_input: { command: 'adb shell ls' },
            error: 'error: device unauthorized during shell attach'
          },
          project: 'repo:app'
        },
        adbStore
      )).records.map(r => r.id)
    ).toEqual(['err-adb'])

    // Self-identifying entity in needle ('cuda') allows PyTorch CUDA record to match plain `python3 train.py`
    const cudaRec: ErrorRecord = {
      id: 'err-cuda-oom',
      type: 'error',
      errorText: 'RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB',
      resolution: 'Reduce batch size or free GPU memory first',
      scope: 'global',
      project: '',
      context: { tool: 'pytorch' },
      entities: ['pytorch', 'cuda']
    }
    expect(
      (await lookupFailureMemoriesCore(
        {
          payload: {
            tool_name: 'Bash',
            tool_input: { command: 'python3 train.py' },
            error: 'RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB'
          },
          project: 'repo:ml'
        },
        makeSingleHitStore(cudaRec)
      )).records.map(r => r.id)
    ).toEqual(['err-cuda-oom'])

    // Universal python3 SyntaxError still matches any Python invocation
    const pySyntaxRec: ErrorRecord = {
      id: 'err-py-fstring',
      type: 'error',
      errorText: 'SyntaxError: unexpected character after line continuation character',
      resolution: 'Assign values to plain variables outside f-string braces',
      scope: 'global',
      project: '',
      context: { tool: 'python3 -c' }
    }
    expect(
      (await lookupFailureMemoriesCore(
        {
          payload: {
            tool_name: 'Bash',
            tool_input: { command: 'ssh host "pytest test_script.py"' },
            error: 'SyntaxError: unexpected character after line continuation character'
          },
          project: 'repo:any'
        },
        makeSingleHitStore(pySyntaxRec)
      )).records.map(r => r.id)
    ).toEqual(['err-py-fstring'])
  })
})
