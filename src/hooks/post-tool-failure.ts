#!/usr/bin/env node

import fs from 'fs'
import {
  extractFailureSignature,
  isPlainObject,
  lookupFailureMemoriesCore,
  systemClock,
  type FailureLookupResult,
  type FailureSignature,
  type MemoryBm25Store
} from '@claude-memory/core'
import { loadConfig } from '../lib/config.js'
import { findAncestorProjects, findGitRoot } from '../lib/context.js'
import { queryDaemon } from '../lib/daemon-client.js'
import { isProcessEntrypoint } from '../lib/node-runtime.js'
import { canonicalizePath } from '../lib/paths.js'
import { isCatchAllDirectory, resolveAttributionScope } from '../lib/scope-attribution.js'
import { loadSessionTracking, markInjectedForSuppression } from '../lib/session-tracking.js'
import { loadSettings } from '../lib/settings.js'
import { DEFAULT_CONFIG, type Config, type PostToolUseFailureInput } from '../lib/types.js'

export { extractFailureSignature, type FailureLookupResult, type FailureSignature }

/**
 * Fast, deterministic (<50ms, ZERO LLM, ZERO remote embedding) lookup for known
 * fixes, warnings, and working commands matching a tool failure.
 */
export async function lookupFailureMemories(
  payload: PostToolUseFailureInput | Record<string, unknown>,
  config: Config = DEFAULT_CONFIG,
  options: {
    minBm25Score?: number
    maxMatches?: number
    maxTimestamp?: number
    skipSuppression?: boolean
  } = {}
): Promise<FailureLookupResult> {
  const cwd = typeof payload.cwd === 'string' ? payload.cwd : ''
  const sessionId = typeof payload.session_id === 'string' ? payload.session_id : undefined
  const gitRoot = cwd ? findGitRoot(cwd) : undefined
  const attribution = resolveAttributionScope(cwd, gitRoot)
  const project = attribution.isCatchAll ? undefined : attribution.project
  const ancestorProjects = project
    ? findAncestorProjects(project).filter(p => !isCatchAllDirectory(p))
    : []
  const linkedWorkspaces = (config.linkedWorkspaces ?? [])
    .map(w => canonicalizePath(w))
    .filter(w => w && w !== project && !isCatchAllDirectory(w))

  const suppressedIds = new Set<string>()
  if (!options.skipSuppression && sessionId) {
    const session = loadSessionTracking(
      sessionId,
      config.lancedb.table,
      config.embeddings.dimensions !== undefined ? { embeddingDim: config.embeddings.dimensions } : undefined
    )
    for (const id of session?.recentlyInjectedIds ?? []) {
      suppressedIds.add(id)
    }
  }

  const { bm25Search } = await import('../lib/lancedb.js')
  const lazyBm25Store: MemoryBm25Store = {
    bm25Search: params => bm25Search(params, config)
  }

  return lookupFailureMemoriesCore(
    {
      payload,
      project,
      ancestorProjects,
      linkedWorkspaces,
      onlySharedScopes: attribution.isCatchAll,
      suppressedIds,
      minBm25Score: options.minBm25Score,
      maxMatches: options.maxMatches,
      maxTimestamp: options.maxTimestamp,
      normalizeProject: canonicalizePath
    },
    lazyBm25Store,
    systemClock
  )
}

function readStdinSync(): string {
  try {
    return fs.readFileSync(0, 'utf-8')
  } catch {
    return ''
  }
}

export async function handlePostToolFailurePayload(raw: string): Promise<string | null> {
  if (!raw.trim()) return null

  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return null
  }
  if (!isPlainObject(parsed)) return null

  const eventName = parsed.hook_event_name
  if (eventName !== 'PostToolUseFailure') {
    // Also tolerate failed Bash PostToolUse payloads if explicitly routed here
    if (eventName !== 'PostToolUse') return null
    const resp = isPlainObject(parsed.tool_response) ? parsed.tool_response : null
    const isErr = resp?.is_error === true || (typeof resp?.exitCode === 'number' && resp.exitCode !== 0)
    if (!isErr) return null
  }

  // Fast exit before touching config, daemon, or LanceDB when there is no real diagnostic failure.
  if (!extractFailureSignature(parsed)) return null

  const cwd = typeof parsed.cwd === 'string' ? parsed.cwd : ''
  const projectRoot = cwd ? findGitRoot(cwd) : undefined
  const configRoot = projectRoot ?? (cwd ? canonicalizePath(cwd) : cwd)
  const config = loadConfig(configRoot)
  const settings = loadSettings()

  let result: FailureLookupResult | null = null
  let suppressionTrackedByDaemon = false
  if (settings.enableWarmDaemon !== false) {
    const daemonResp = await queryDaemon<FailureLookupResult>(
      '/post-tool-failure',
      { payload: parsed, config, trackSuppression: true },
      { timeoutMs: 1200 }
    )
    if (daemonResp && typeof daemonResp.durationMs === 'number') {
      result = daemonResp
      suppressionTrackedByDaemon = true
    }
  }

  if (!result) {
    const { closeLanceDB, initLanceDB } = await import('../lib/lancedb.js')
    await initLanceDB(config)
    try {
      result = await lookupFailureMemories(parsed, config)
    } finally {
      await closeLanceDB()
    }
  }

  if (!result.context || result.records.length === 0) return null

  const sessionId = typeof parsed.session_id === 'string' ? parsed.session_id : undefined
  if (!suppressionTrackedByDaemon && sessionId && settings.enableTopicSuppression) {
    try {
      markInjectedForSuppression(
        sessionId,
        result.records.map(r => r.id),
        settings.recentlyInjectedWindow,
        config.lancedb.table,
        config.embeddings.dimensions !== undefined ? { embeddingDim: config.embeddings.dimensions } : undefined
      )
    } catch {
      // non-fatal
    }
  }

  return JSON.stringify({
    hookSpecificOutput: {
      hookEventName: 'PostToolUseFailure',
      additionalContext: result.context
    }
  })
}

async function main(): Promise<void> {
  try {
    const output = await handlePostToolFailurePayload(readStdinSync())
    if (output) {
      process.stdout.write(output)
    }
  } catch (error) {
    console.error('[claude-memory] post-tool-failure hook failed:', error)
  }
}

if (isProcessEntrypoint(import.meta.url)) {
  void main().finally(() => {
    process.exitCode = 0
  })
}
