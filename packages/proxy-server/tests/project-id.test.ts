import { describe, expect, it } from 'bun:test'
import {
  extractGitRemoteSlug,
  formatPortableProjectLabel,
  isCatchAllDirectory,
  isEphemeralWorktreePath,
  normalizePortableProject
} from '@claude-memory/core'

describe('portable project normalization (@claude-memory/core)', () => {
  it('detects catch-all directories across POSIX, home, temp, and Windows paths', () => {
    const catchAlls = [
      '',
      '   ',
      '/',
      '///',
      '~',
      '~/',
      '~/Downloads',
      '~/Desktop',
      '/root',
      '/home',
      '/home/alice',
      '/home/alice/',
      '/home/alice/Downloads',
      '/home/alice/Desktop',
      '/Users',
      '/Users/alice',
      '/Users/alice/',
      '/Users/alice/Downloads',
      '/Users/alice/Desktop',
      '/tmp',
      '/tmp/scratch',
      '/tmp/foo/../bar',
      '/var/tmp',
      '/var/tmp/build-123',
      '/private/tmp',
      '/private/tmp/x',
      '/private/var/tmp',
      '/private/var/tmp/y',
      'C:/',
      'C:\\',
      'C:\\Users\\alice',
      'C:\\Users\\alice\\Downloads',
      'C:/Users/alice/Desktop',
      'C:\\Temp',
      'C:\\Temp\\scratch',
      'C:\\Windows\\Temp',
      'C:\\Windows\\Temp\\x',
      '/home/alice/code/../Downloads'
    ]

    for (const dir of catchAlls) {
      expect(isCatchAllDirectory(dir)).toBe(true)
    }

    const nonCatchAlls = [
      '/home/alice/my-app',
      '/Users/alice/code/my-app',
      '/root/my-app',
      '/var/nonexistent-builds/repo-x///',
      '/nonexistent/host/machine/repo/my-service/',
      'C:\\Users\\tom\\src\\widget-svc\\',
      'repo:my-app',
      'git:github.com/org/repo'
    ]

    for (const dir of nonCatchAlls) {
      expect(isCatchAllDirectory(dir)).toBe(false)
    }
  })

  it('normalizes cross-OS project paths to identical repo:<basename> identifiers', () => {
    expect(normalizePortableProject('/home/luthriel/Programming/widget-svc')).toEqual({
      scope: 'project',
      project: 'repo:widget-svc',
      cwd: '/home/luthriel/Programming/widget-svc'
    })
    expect(normalizePortableProject('/Users/tom/Code/widget-svc/')).toEqual({
      scope: 'project',
      project: 'repo:widget-svc',
      cwd: '/Users/tom/Code/widget-svc'
    })
    expect(normalizePortableProject('C:\\Users\\tom\\src\\widget-svc\\')).toEqual({
      scope: 'project',
      project: 'repo:widget-svc',
      cwd: 'C:/Users/tom/src/widget-svc'
    })
    expect(normalizePortableProject('/var/nonexistent-builds/repo-x///')).toEqual({
      scope: 'project',
      project: 'repo:repo-x',
      cwd: '/var/nonexistent-builds/repo-x'
    })
  })

  it('maps catch-all and empty directories to environment scope with empty project', () => {
    expect(normalizePortableProject('/tmp/scratch')).toEqual({
      scope: 'environment',
      project: '',
      cwd: '/tmp/scratch'
    })
    expect(normalizePortableProject('/home/luthriel/Downloads')).toEqual({
      scope: 'environment',
      project: '',
      cwd: '/home/luthriel/Downloads'
    })
    expect(normalizePortableProject(null)).toEqual({
      scope: 'environment',
      project: ''
    })
    expect(normalizePortableProject('')).toEqual({
      scope: 'environment',
      project: ''
    })
  })

  it('extracts git:<host>/<org>/<repo> from explicit git remotes and ignores casual prose issue URLs', () => {
    expect(extractGitRemoteSlug('Remote: git@github.com:acme/widget-svc.git')).toBe(
      'git:github.com/acme/widget-svc'
    )
    expect(extractGitRemoteSlug('ssh://git@GitLab.COM:2222/team/sub/repo.git')).toBe(
      'git:gitlab.com/team/sub/repo'
    )
    expect(extractGitRemoteSlug('https://github.com/acme/widget-svc.git')).toBe(
      'git:github.com/acme/widget-svc'
    )
    expect(extractGitRemoteSlug('origin https://bitbucket.org/org/repo (fetch)')).toBe(
      'git:bitbucket.org/org/repo'
    )
    expect(extractGitRemoteSlug('See issue https://github.com/other/repo/issues/12 for context')).toBeNull()

    expect(
      normalizePortableProject('/Users/alice/work/local-folder', {
        text: 'git@github.com:acme/widget-svc.git'
      })
    ).toEqual({
      scope: 'project',
      project: 'repo:local-folder',
      cwd: '/Users/alice/work/local-folder',
      remoteSlug: 'git:github.com/acme/widget-svc'
    })

    // Casual URL does not override repo:<basename>
    expect(
      normalizePortableProject('/Users/alice/work/my-app', {
        text: 'Please check https://github.com/other/repo/issues/12'
      })
    ).toEqual({
      scope: 'project',
      project: 'repo:my-app',
      cwd: '/Users/alice/work/my-app'
    })
  })

  it('formats portable project labels cleanly without calling path.basename blindly on catch-alls', () => {
    expect(formatPortableProjectLabel('repo:foo')).toBe('foo')
    expect(formatPortableProjectLabel('git:github.com/acme/app')).toBe('acme/app')
    expect(formatPortableProjectLabel('git:gitlab.com/team/sub/app')).toBe('team/sub/app')
    expect(formatPortableProjectLabel('')).toBe('')
    expect(formatPortableProjectLabel('/home/alice')).toBe('')
    expect(formatPortableProjectLabel('/tmp/scratch')).toBe('')
    expect(formatPortableProjectLabel('/Users/alice/Downloads')).toBe('')
    expect(formatPortableProjectLabel('/Users/alice/code/my-app')).toBe('my-app')
  })

  it('unwraps .claude/worktrees/<name> to enclosing repo and avoids repo:<hash> for ephemeral swarm worktrees', () => {
    expect(
      normalizePortableProject('/mnt/Programming/varde/.claude/worktrees/showcase-video')
    ).toEqual({
      scope: 'project',
      project: 'repo:varde',
      cwd: '/mnt/Programming/varde/.claude/worktrees/showcase-video'
    })
    expect(
      normalizePortableProject('/mnt/Programming/varde/.claude/worktrees/showcase-video/backend')
    ).toEqual({
      scope: 'project',
      project: 'repo:varde',
      cwd: '/mnt/Programming/varde/.claude/worktrees/showcase-video/backend'
    })

    expect(isEphemeralWorktreePath('/home/luthriel/.cache/codex-swarm/worktrees/e28bf565')).toBe(true)
    expect(isEphemeralWorktreePath('/home/luthriel/.cache/antigravity-swarm/worktrees/1234abcd')).toBe(true)
    expect(isEphemeralWorktreePath('/tmp/codex-swarm-worktrees/2e0141e9')).toBe(true)
    expect(isEphemeralWorktreePath('/mnt/Programming/varde')).toBe(false)

    // Without git remote hint, ephemeral swarm worktrees never invent repo:<hash>
    expect(
      normalizePortableProject('/home/luthriel/.cache/codex-swarm/worktrees/e28bf565')
    ).toEqual({
      scope: 'environment',
      project: '',
      cwd: '/home/luthriel/.cache/codex-swarm/worktrees/e28bf565'
    })
    expect(
      normalizePortableProject('/home/luthriel/.cache/antigravity-swarm/worktrees/1234abcd')
    ).toEqual({
      scope: 'environment',
      project: '',
      cwd: '/home/luthriel/.cache/antigravity-swarm/worktrees/1234abcd'
    })
    expect(
      normalizePortableProject('/tmp/codex-swarm-worktrees/2e0141e9')
    ).toEqual({
      scope: 'environment',
      project: '',
      cwd: '/tmp/codex-swarm-worktrees/2e0141e9'
    })

    // With explicit git remote hint, maps to canonical repo:<name>
    expect(
      normalizePortableProject('/home/luthriel/.cache/codex-swarm/worktrees/e28bf565', {
        text: 'git@github.com:org/cortex.git'
      })
    ).toEqual({
      scope: 'project',
      project: 'repo:cortex',
      cwd: '/home/luthriel/.cache/codex-swarm/worktrees/e28bf565',
      remoteSlug: 'git:github.com/org/cortex'
    })
  })
})
