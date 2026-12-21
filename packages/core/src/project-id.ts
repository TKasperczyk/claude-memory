export interface PortableProject {
  scope: 'environment' | 'project'
  project: string
  cwd?: string
  remoteSlug?: string
}

const POSIX_CATCH_ALL_EXACT = new Set([
  '/',
  '/root',
  '/home',
  '/Users',
  '~',
  '/mnt',
  '/media',
  '/opt',
  '/srv',
  '/var'
])
const POSIX_HOME_CATCH_ALL_SUBDIR_RE =
  /^(?:~|\/root|\/(?:home|Users)\/[^/]+)\/(?:Downloads|Desktop|Documents|Programming|Projects|Repos|Workspaces|tmp)$/i
const POSIX_MNT_CATCH_ALL_SUBDIR_RE = /^\/mnt\/(?:Programming|Projects|Repos|Workspaces)$/i
const CLAUDE_WORKTREE_SEGMENT_RE = /\/\.claude\/worktrees\/[^/]+(?:\/.*)?$/
const MANUAL_WORKTREE_BASENAME_RE = /^([a-zA-Z0-9._][a-zA-Z0-9._-]*?)(?:-worktree(?:-[^/]+)?|-wt-[^/]+)$/i
const EPHEMERAL_SWARM_WORKTREE_RE =
  /(?:^|\/)(?:\.cache\/)?(?:codex-swarm|claude-swarm|antigravity-swarm)(?:\/worktrees|-worktrees)\/[0-9a-f]{6,}(?:\/.*)?$/i

function stripManualWorktreeSuffix(rawBasename: string, remoteRepoName?: string | null): string {
  if (remoteRepoName && remoteRepoName.toLowerCase() === rawBasename.toLowerCase()) {
    return rawBasename
  }
  const match = MANUAL_WORKTREE_BASENAME_RE.exec(rawBasename)
  if (!match?.[1] || match[1].toLowerCase() === 'git') {
    return rawBasename
  }
  return match[1]
}

/**
 * Pure string path normalization (POSIX + Windows drive paths + `~` home-relative),
 * resolving `.` and `..` segments without touching the host filesystem or `os`.
 */
function cleanPath(raw: string): string {
  const trimmed = raw.trim()
  if (!trimmed) return ''

  const slashNormalized = trimmed.replace(/\\/g, '/').replace(/\/+/g, '/')

  let prefix = ''
  let rest = slashNormalized

  const winDriveMatch = slashNormalized.match(/^([A-Za-z]:)(?:\/(.*))?$/)
  if (winDriveMatch) {
    prefix = `${winDriveMatch[1]}/`
    rest = winDriveMatch[2] ?? ''
  } else if (slashNormalized.startsWith('/')) {
    prefix = '/'
    rest = slashNormalized.slice(1)
  } else if (slashNormalized === '~' || slashNormalized.startsWith('~/')) {
    prefix = '~'
    rest = slashNormalized === '~' ? '' : slashNormalized.slice(2)
  }

  const parts = rest.split('/')
  const stack: string[] = []
  for (const part of parts) {
    if (!part || part === '.') continue
    if (part === '..') {
      if (stack.length > 0 && stack[stack.length - 1] !== '..') {
        stack.pop()
      } else if (!prefix) {
        stack.push('..')
      }
      continue
    }
    stack.push(part)
  }

  if (prefix === '~') {
    return stack.length === 0 ? '~' : `~/${stack.join('/')}`
  }
  if (prefix) {
    return stack.length === 0 ? prefix : `${prefix}${stack.join('/')}`
  }
  return stack.join('/')
}

export function isPathWithin(location: string, directory: string): boolean {
  const cwd = cleanPath(directory)
  if (!cwd) return false
  const path = cleanPath(location)
  return path === cwd || path.startsWith(cwd.endsWith('/') ? cwd : `${cwd}/`)
}

export function isCatchAllDirectory(dirPath: string): boolean {
  if (typeof dirPath !== 'string') return true
  const trimmed = dirPath.trim()
  if (!trimmed) return true
  if (trimmed.startsWith('repo:') || trimmed.startsWith('git:')) return false

  const cleaned = cleanPath(trimmed)
  if (!cleaned) return true

  if (POSIX_CATCH_ALL_EXACT.has(cleaned)) return true
  if (POSIX_HOME_CATCH_ALL_SUBDIR_RE.test(cleaned)) return true
  if (POSIX_MNT_CATCH_ALL_SUBDIR_RE.test(cleaned)) return true

  // /home/<user> and /Users/<user>
  if (/^\/(?:home|Users)\/[^/]+$/.test(cleaned)) return true

  // Temp directories
  if (/^\/(?:private\/)?(?:var\/)?tmp(?:\/.*)?$/.test(cleaned)) return true

  // Windows catch-all directories (case-insensitive)
  if (/^[a-z]:\/$/i.test(cleaned)) return true
  if (/^[a-z]:\/users\/[^/]+(?:\/(?:downloads|desktop|documents|programming|projects|repos|workspaces|temp|tmp))?$/i.test(cleaned)) return true
  if (/^[a-z]:\/(?:programming|projects|repos|workspaces)$/i.test(cleaned)) return true
  if (/^[a-z]:\/(?:windows\/)?temp(?:\/.*)?$/i.test(cleaned)) return true

  return false
}

const PROTOCOL_REMOTE_RE =
  /\b(?:ssh|git):\/\/(?:[^@\s/]+@)?([a-zA-Z0-9.-]+)(?::\d+)?\/([a-zA-Z0-9._-]+(?:\/[a-zA-Z0-9._-]+)+?)(?:\.git)?(?=$|[\s"'<>),;])/i
const HTTPS_DOT_GIT_REMOTE_RE =
  /\bhttps?:\/\/(?:[^@\s/]+@)?([a-zA-Z0-9.-]+)\/([a-zA-Z0-9._-]+(?:\/[a-zA-Z0-9._-]+)+?)\.git(?=$|[\s"'<>),;])/i
const SCP_REMOTE_RE =
  /(?<![/:])\bgit@([a-zA-Z0-9.-]+):([a-zA-Z0-9._-]+(?:\/[a-zA-Z0-9._-]+)+?)(?:\.git)?(?=$|[\s"'<>),;])/i
const EXPLICIT_REMOTE_LINE_RE =
  /(?:^|[\r\n])\s*(?:origin|upstream|remote(?:\.[a-zA-Z0-9._-]+)?\.url|git[ _-]?remote|repository)\s*(?:[:=]|\s)\s*https?:\/\/(?:[^@\s/]+@)?([a-zA-Z0-9.-]+)\/([a-zA-Z0-9._-]+(?:\/[a-zA-Z0-9._-]+)+?)(?:\.git)?(?=$|[\s"'<>),;])/i

function formatGitSlug(host: string, rawPath: string): string | null {
  const normalizedHost = host.trim().toLowerCase()
  const cleanedPath = rawPath.trim().replace(/\/+$/, '').replace(/\.git$/i, '')
  if (!normalizedHost || !cleanedPath || !cleanedPath.includes('/')) return null
  return `git:${normalizedHost}/${cleanedPath}`
}

export function extractGitRemoteSlug(text: string): string | null {
  if (typeof text !== 'string' || !text.trim()) return null

  for (const re of [
    PROTOCOL_REMOTE_RE,
    HTTPS_DOT_GIT_REMOTE_RE,
    SCP_REMOTE_RE,
    EXPLICIT_REMOTE_LINE_RE
  ]) {
    const match = re.exec(text)
    if (match?.[1] && match[2]) {
      const slug = formatGitSlug(match[1], match[2])
      if (slug) return slug
    }
  }

  return null
}

export function isEphemeralWorktreePath(dirPath?: string | null): boolean {
  if (typeof dirPath !== 'string') return false
  const cleaned = cleanPath(dirPath)
  if (!cleaned) return false
  return EPHEMERAL_SWARM_WORKTREE_RE.test(cleaned)
}

export function normalizePortableProject(
  dirPath?: string | null,
  hints?: { text?: string }
): PortableProject {
  if (typeof dirPath === 'string') {
    const rawTrimmed = dirPath.trim()
    if (rawTrimmed.startsWith('repo:')) {
      const repoBody = rawTrimmed.slice(5)
      const remoteSlugHint = hints?.text ? extractGitRemoteSlug(hints.text) : null
      const remoteRepoNameHint = remoteSlugHint?.split('/').filter(Boolean).pop() ?? null
      return {
        scope: 'project',
        project: `repo:${stripManualWorktreeSuffix(repoBody, remoteRepoNameHint)}`
      }
    }
    if (rawTrimmed.startsWith('git:')) {
      return {
        scope: 'project',
        project: rawTrimmed
      }
    }
  }

  const cleaned = typeof dirPath === 'string' ? cleanPath(dirPath) : ''
  if (!cleaned || isCatchAllDirectory(cleaned)) {
    return {
      scope: 'environment',
      project: '',
      ...(cleaned ? { cwd: cleaned } : {})
    }
  }

  const remoteSlug = hints?.text ? extractGitRemoteSlug(hints.text) : null
  const remoteRepoName = remoteSlug?.split('/').filter(Boolean).pop() ?? null

  if (EPHEMERAL_SWARM_WORKTREE_RE.test(cleaned)) {
    if (remoteRepoName) {
      return {
        scope: 'project',
        project: `repo:${remoteRepoName}`,
        cwd: cleaned,
        ...(remoteSlug ? { remoteSlug } : {})
      }
    }
    return {
      scope: 'environment',
      project: '',
      cwd: cleaned
    }
  }

  // Unwrap `.claude/worktrees/<name>` (and any subdirectory under it) back to the enclosing repo.
  const effectivePath = CLAUDE_WORKTREE_SEGMENT_RE.test(cleaned)
    ? cleaned.replace(CLAUDE_WORKTREE_SEGMENT_RE, '')
    : cleaned

  if (!effectivePath || isCatchAllDirectory(effectivePath)) {
    return {
      scope: 'environment',
      project: '',
      cwd: cleaned
    }
  }

  const segments = effectivePath.split('/').filter(Boolean)
  const rawBasename = segments[segments.length - 1]
  if (!rawBasename) {
    return {
      scope: 'environment',
      project: '',
      cwd: cleaned
    }
  }
  const basename = stripManualWorktreeSuffix(rawBasename, remoteRepoName)

  return {
    scope: 'project',
    project: `repo:${basename}`,
    cwd: cleaned,
    ...(remoteSlug ? { remoteSlug } : {})
  }
}

export const MAX_REPO_PROJECT_CANDIDATES = 16
const MIN_BARE_PROJECT_MENTION_CHARS = 3

/**
 * `<workspace root>/<repo>` where the root is a known catch-all code directory. Group 2
 * captures a following `/`, which marks the segment as a directory rather than a file.
 */
const WORKSPACE_REPO_PATH_RE =
  /(?<![\w.~/-])((?:~|\/root|\/mnt|\/(?:home|Users)\/[\w.-]+)\/(?:Programming|Projects|Repos|Workspaces)\/[\w.-]*[\w-])(\/)?/gi
/** A bare segment ending in an extension (`CLAUDE.md`) is a workspace-root file, not a repo. */
const FILE_LIKE_SEGMENT_RE = /\.[A-Za-z][A-Za-z0-9]{0,7}$/
const SWARM_WORKTREE_CONTAINER_RE = /^(?:codex|claude|antigravity)-swarm(?:-worktrees)?$/i

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/** Resolves a workspace path (or `repo:`/`git:` slug) to its canonical `repo:<name>`, if any. */
export function resolveRepoProjectFromPath(pathOrSlug: string): string | null {
  const trimmed = pathOrSlug.trim()
  if (!trimmed) return null
  if (trimmed.startsWith('git:')) {
    const name = trimmed.slice(4).split('/').filter(Boolean).pop()
    return name ? `repo:${name}` : null
  }
  const normalized = normalizePortableProject(trimmed)
  if (normalized.scope !== 'project' || !normalized.project.startsWith('repo:')) return null
  const name = normalized.project.slice(5)
  if (!name || name.startsWith('.') || SWARM_WORKTREE_CONTAINER_RE.test(name)) return null
  return normalized.project
}

export interface RepoProjectCandidateOptions {
  /**
   * Active `repo:<name>` projects. When given, explicit `repo:<name>` and word-boundary bare
   * `<name>` mentions also count, and path candidates are restricted to these projects and
   * returned in their canonical casing.
   */
  knownProjects?: readonly string[]
  limit?: number
}

/**
 * Derives `repo:<name>` candidates from free text (prompt or tool-call inputs), ordered
 * by first appearance. Only paths under a workspace root (`~/Programming/<repo>`,
 * `/mnt/Projects/<repo>`, ...) count, so worktrees and nested files map to their repo
 * while catch-all directories and unresolvable swarm worktrees are ignored.
 */
export function extractRepoProjectCandidates(
  text: string,
  options: RepoProjectCandidateOptions = {}
): string[] {
  if (typeof text !== 'string' || !text) return []
  const limit = options.limit ?? MAX_REPO_PROJECT_CANDIDATES
  const knownByLowerCase = options.knownProjects
    ? new Map(options.knownProjects.map(known => [known.toLowerCase(), known]))
    : null
  const hits: Array<{ index: number; project: string }> = []

  for (const match of text.matchAll(WORKSPACE_REPO_PATH_RE)) {
    const [, repoPath, trailingSlash] = match
    if (!trailingSlash && FILE_LIKE_SEGMENT_RE.test(repoPath)) continue
    const resolved = resolveRepoProjectFromPath(repoPath)
    const project = resolved && knownByLowerCase ? knownByLowerCase.get(resolved.toLowerCase()) : resolved
    if (project) hits.push({ index: match.index ?? 0, project })
  }

  for (const known of options.knownProjects ?? []) {
    if (!known.startsWith('repo:')) continue
    const name = known.slice(5)
    if (name.length < MIN_BARE_PROJECT_MENTION_CHARS) continue
    const mention = new RegExp(
      `(?<![\\w-])(?:repo:)?${escapeRegExp(name)}(?![\\w-]|\\.\\w)`,
      'i'
    ).exec(text)
    if (mention) hits.push({ index: mention.index, project: known })
  }

  hits.sort((a, b) => a.index - b.index || (a.project < b.project ? -1 : a.project > b.project ? 1 : 0))
  const seen = new Set<string>()
  const result: string[] = []
  for (const hit of hits) {
    const key = hit.project.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    result.push(hit.project)
    if (result.length >= limit) break
  }
  return result
}

export function formatPortableProjectLabel(project: string): string {
  if (typeof project !== 'string') return ''
  const trimmed = project.trim()
  if (!trimmed) return ''

  if (trimmed.startsWith('repo:')) {
    return stripManualWorktreeSuffix(trimmed.slice(5))
  }

  if (trimmed.startsWith('git:')) {
    const parts = trimmed.slice(4).split('/').filter(Boolean)
    if (parts.length >= 2) {
      return parts.slice(1).join('/')
    }
    return parts[0] ?? ''
  }

  if (isCatchAllDirectory(trimmed)) {
    return ''
  }

  const cleaned = cleanPath(trimmed)
  const effectivePath = CLAUDE_WORKTREE_SEGMENT_RE.test(cleaned)
    ? cleaned.replace(CLAUDE_WORKTREE_SEGMENT_RE, '')
    : cleaned
  if (!effectivePath || isCatchAllDirectory(effectivePath)) {
    return ''
  }
  const segments = effectivePath.split('/').filter(Boolean)
  const rawBasename = segments[segments.length - 1]
  return rawBasename ? stripManualWorktreeSuffix(rawBasename) : ''
}
