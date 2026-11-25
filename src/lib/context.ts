import fs from 'fs'
import path from 'path'
import { execFileSync } from 'child_process'
import {
  CONTEXT_PREAMBLE,
  buildContext as buildContextCore,
  dedupeAndTrim,
  estimateTokens,
  extractCommandSignals,
  extractErrorSignals,
  extractSignalsFromPrompt,
  formatProvenanceLabel as formatProvenanceLabelCore,
  formatRecordSnippet,
  formatRelativeAge,
  stripNoiseWords,
  type BuildContextOptions,
  type ContextBuildResult,
  type ContextSignals,
  type DiagnosticBuildContextOptions,
  type DiagnosticContextResult,
  type MemoryRecord,
  type PromptSignals,
  type ScoredRecord,
  type StandardBuildContextOptions
} from '@claude-memory/core'
import { canonicalizePath } from './paths.js'
import { DEFAULT_CONFIG, type Config } from './types.js'

export {
  CONTEXT_PREAMBLE,
  dedupeAndTrim,
  estimateTokens,
  extractCommandSignals,
  extractErrorSignals,
  extractSignalsFromPrompt,
  formatRecordSnippet,
  formatRelativeAge,
  stripNoiseWords,
  type BuildContextOptions,
  type ContextBuildResult,
  type ContextSignals,
  type DiagnosticBuildContextOptions,
  type PromptSignals,
  type StandardBuildContextOptions
}

const GIT_ROOT_CACHE_TTL_MS = 30 * 1000

export function extractSignals(prompt: string, cwd: string, projectRoot?: string): ContextSignals {
  const { errors, commands } = extractSignalsFromPrompt(prompt)
  const resolvedProjectRoot = projectRoot ? canonicalizePath(projectRoot) : findGitRoot(cwd)
  const projectName = resolvedProjectRoot ? path.basename(resolvedProjectRoot) : path.basename(cwd)

  return {
    errors,
    commands,
    projectRoot: resolvedProjectRoot,
    projectName
  }
}

export function buildContext(
  records: MemoryRecord[],
  config?: Config,
  options?: StandardBuildContextOptions
): ContextBuildResult
export function buildContext(
  records: ScoredRecord[],
  config?: Config,
  options?: StandardBuildContextOptions
): ContextBuildResult
export function buildContext(
  records: ScoredRecord[],
  config: Config,
  options: DiagnosticBuildContextOptions
): DiagnosticContextResult
export function buildContext(
  records: Array<MemoryRecord | ScoredRecord>,
  config: Config = DEFAULT_CONFIG,
  options: BuildContextOptions = {}
): ContextBuildResult | DiagnosticContextResult {
  const formatProjectLabel = options.formatProjectLabel ?? (project => path.basename(project))
  if (options.diagnostic === true) {
    return buildContextCore(records as ScoredRecord[], config, {
      ...options,
      diagnostic: true,
      formatProjectLabel
    })
  }
  return buildContextCore(records as ScoredRecord[], config, {
    ...options,
    diagnostic: false,
    formatProjectLabel
  })
}

export function formatProvenanceLabel(record: MemoryRecord): string {
  return formatProvenanceLabelCore(record, project => path.basename(project))
}

type GitRootCacheEntry = {
  value?: string
  checkedAt: number
}

const gitRootCache = new Map<string, GitRootCacheEntry>()

function readGitRootCache(cwd: string): GitRootCacheEntry | null {
  const cached = gitRootCache.get(cwd)
  if (!cached) return null
  if (!isGitRootCacheEntryValid(cwd, cached)) {
    gitRootCache.delete(cwd)
    return null
  }
  return cached
}

function isGitRootCacheEntryValid(cwd: string, entry: GitRootCacheEntry): boolean {
  if (Date.now() - entry.checkedAt > GIT_ROOT_CACHE_TTL_MS) return false
  if (entry.value) {
    if (!fs.existsSync(entry.value)) return false
    if (!hasGitMarker(entry.value)) return false
    return true
  }
  if (hasGitMarker(cwd)) return false
  return true
}

function hasGitMarker(root: string): boolean {
  try {
    const marker = path.join(root, '.git')
    const stats = fs.statSync(marker, { throwIfNoEntry: false })
    if (!stats) return false
    // Worktrees and submodules store a pointer file rather than a directory.
    if (stats.isFile()) return true
    // A real repository directory always contains HEAD. A bare existence check
    // treats a stray empty `.git` directory as a project root, which pulls that
    // ancestor's memories into every descendant project's retrieval.
    return stats.isDirectory() && fs.existsSync(path.join(marker, 'HEAD'))
  } catch {
    return false
  }
}

export function findGitRoot(cwd: string): string | undefined {
  if (!cwd) return undefined
  const canonicalCwd = canonicalizePath(cwd)
  const cached = readGitRootCache(canonicalCwd)
  if (cached) return cached.value
  try {
    const output = execFileSync('git', ['rev-parse', '--show-toplevel'], {
      cwd: canonicalCwd,
      stdio: ['ignore', 'pipe', 'ignore'],
      encoding: 'utf-8',
      timeout: 500
    }).trim()
    const root = output ? canonicalizePath(output) : undefined
    gitRootCache.set(canonicalCwd, { value: root, checkedAt: Date.now() })
    return root
  } catch {
    gitRootCache.set(canonicalCwd, { value: undefined, checkedAt: Date.now() })
    return undefined
  }
}

/**
 * Returns ancestor project paths for a given project root.
 * Walks up the directory tree looking for parent git roots (e.g. when cwd is
 * inside a git submodule). This allows retrieval to match records stored at
 * parent project level.
 */
export function findAncestorProjects(projectRoot: string): string[] {
  const canonicalRoot = canonicalizePath(projectRoot)
  const ancestors: string[] = []
  const seen = new Set<string>([canonicalRoot])
  let dir = path.dirname(canonicalRoot)
  const root = path.parse(canonicalRoot).root
  while (dir !== root && dir !== canonicalRoot) {
    if (hasGitMarker(dir)) {
      const canonicalAncestor = canonicalizePath(dir)
      if (!seen.has(canonicalAncestor)) {
        seen.add(canonicalAncestor)
        ancestors.push(canonicalAncestor)
      }
    }
    dir = path.dirname(dir)
  }
  return ancestors
}
