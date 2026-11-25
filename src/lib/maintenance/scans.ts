import fs from 'fs'
import { homedir } from 'os'
import path from 'path'
import {
  EMBEDDING_DIM,
  QUERY_PAGE_SIZE,
  findGlobalCandidatesCore,
  findLowUsageHighRetrievalCore,
  findLowUsageRecordsCore,
  findStaleRecordsCore,
  findStaleUnusedRecordsCore,
  isRecordTtlExpired,
  isValidEmbedding as isValidEmbeddingCore,
  normalizeStep,
  resolveEffectiveTtlDays,
  systemClock,
  type MemoryRecord,
  type ValidityResult
} from '@claude-memory/core'
import { createLanceDbMemoryStore } from '../core-adapters.js'
import { queryRecords } from '../lancedb.js'
import { resolveMaintenanceSettings, type MaintenanceSettings } from '../settings.js'
import { DEFAULT_CONFIG, type Config } from '../types.js'

export {
  QUERY_PAGE_SIZE,
  isRecordTtlExpired,
  resolveEffectiveTtlDays,
  type ValidityResult
}

const COMMAND_EXISTS_CACHE_TTL_MS = 2 * 60 * 1000

const POSIX_SHELL_BUILTINS = new Set([
  '.',
  ':',
  '[',
  '[[',
  'alias',
  'autoload',
  'bg',
  'bind',
  'break',
  'builtin',
  'caller',
  'cd',
  'command',
  'compgen',
  'complete',
  'compopt',
  'continue',
  'declare',
  'dirs',
  'disown',
  'echo',
  'emulate',
  'enable',
  'eval',
  'exec',
  'exit',
  'export',
  'false',
  'fc',
  'fg',
  'getopts',
  'hash',
  'help',
  'history',
  'jobs',
  'kill',
  'let',
  'local',
  'logout',
  'mapfile',
  'popd',
  'printf',
  'pushd',
  'pwd',
  'read',
  'readarray',
  'readonly',
  'return',
  'set',
  'setopt',
  'shift',
  'shopt',
  'source',
  'suspend',
  'test',
  'times',
  'trap',
  'true',
  'type',
  'typeset',
  'ulimit',
  'umask',
  'unalias',
  'unset',
  'unsetopt',
  'wait',
  'whence',
  'which',
  'zmodload',
  'zstyle'
])

export async function findStaleRecords(
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings
): Promise<MemoryRecord[]> {
  return findStaleRecordsCore(createLanceDbMemoryStore(config), resolveMaintenanceSettings(settings), systemClock)
}

export async function findGlobalCandidates(
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings
): Promise<MemoryRecord[]> {
  return findGlobalCandidatesCore(createLanceDbMemoryStore(config), resolveMaintenanceSettings(settings))
}

export async function findLowUsageRecords(
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings
): Promise<MemoryRecord[]> {
  return findLowUsageRecordsCore(createLanceDbMemoryStore(config), resolveMaintenanceSettings(settings))
}

export async function findLowUsageHighRetrieval(
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings
): Promise<MemoryRecord[]> {
  return findLowUsageHighRetrievalCore(createLanceDbMemoryStore(config), resolveMaintenanceSettings(settings))
}

export async function findStaleUnusedRecords(
  config: Config = DEFAULT_CONFIG,
  settings?: MaintenanceSettings
): Promise<MemoryRecord[]> {
  return findStaleUnusedRecordsCore(createLanceDbMemoryStore(config), resolveMaintenanceSettings(settings), systemClock)
}

export async function checkValidity(record: MemoryRecord, settings?: MaintenanceSettings): Promise<ValidityResult> {
  const ttlCheck = isRecordTtlExpired(record)
  if (ttlCheck.expired) {
    return { valid: false, reason: `ttl-expired:${ttlCheck.ttlDays}d` }
  }
  const maintenance = resolveMaintenanceSettings(settings)
  switch (record.type) {
    case 'command': {
      const parsed = parseCommandLine(record.command)
      const command = parsed.executable
      if (!command) {
        return isClearlyProjectLocalCommand(record.command, null, parsed.args)
          ? { valid: true }
          : { valid: false, reason: 'missing-command' }
      }
      const exists = commandExists(command, record.context.cwd ?? record.context.project ?? record.project)
      if (!exists && isClearlyProjectLocalCommand(record.command, command, parsed.args)) return { valid: true }
      return exists ? { valid: true } : { valid: false, reason: `missing-command:${command}` }
    }
    case 'procedure': {
      const baseDir = record.context.project ?? record.project
      const steps = pickProcedureSteps(record.steps, maintenance.procedureStepCheckCount)
      if (steps.length === 0) return { valid: true }

      for (const step of steps) {
        if (!looksLikeShellCommandStep(step, baseDir)) continue
        const parsed = parseCommandLine(step)
        const command = parsed.executable
        if (!command) continue
        const exists = commandExists(command, baseDir)
        if (!exists && isClearlyProjectLocalCommand(step, command, parsed.args)) continue
        if (!exists) return { valid: false, reason: `missing-command:${command}` }
      }

      return { valid: true }
    }
    case 'discovery': {
      return { valid: true }
    }
    case 'error':
      return { valid: true, reason: 'assumed-valid' }
    case 'warning':
      return { valid: true, reason: 'assumed-valid' }
  }
}

export async function fetchRecords(
  filter: string | undefined,
  config: Config,
  includeEmbeddings: boolean
): Promise<MemoryRecord[]> {
  const records: MemoryRecord[] = []
  let offset = 0

  while (true) {
    const batch = await queryRecords(
      {
        filter,
        limit: QUERY_PAGE_SIZE,
        offset,
        includeEmbeddings
      },
      config
    )

    if (batch.length === 0) break
    records.push(...batch)
    if (batch.length < QUERY_PAGE_SIZE) break
    offset += batch.length
  }

  return records
}

export function isValidEmbedding(
  embedding: number[] | undefined,
  expectedDim: number = EMBEDDING_DIM
): embedding is number[] {
  return isValidEmbeddingCore(embedding, expectedDim)
}

function pickProcedureSteps(steps: string[], maxSteps: number): string[] {
  const normalized = steps
    .map(step => normalizeStep(step))
    .filter(step => step.length > 0)
  return normalized.slice(0, maxSteps)
}

function extractExecutable(commandLine: string): string | null {
  return parseCommandLine(commandLine).executable
}

const PACKAGE_MANAGER_COMMANDS = new Set(['npm', 'pnpm', 'yarn', 'bun'])
const PROJECT_LOCAL_COMMANDS = new Set(['npx', 'tsx', 'node', 'python', 'python3', 'uv', 'uvx'])
const KNOWN_SHELL_COMMANDS = new Set([
  'adb',
  'awk',
  'bun',
  'cargo',
  'cat',
  'chmod',
  'chown',
  'cmake',
  'cp',
  'curl',
  'docker',
  'find',
  'ffmpeg',
  'git',
  'go',
  'grep',
  'ls',
  'magick',
  'make',
  'mkdir',
  'mv',
  'node',
  'npm',
  'npx',
  'pnpm',
  'python',
  'python3',
  'pytest',
  'rm',
  'rsync',
  'scp',
  'sed',
  'ssh',
  'systemctl',
  'tar',
  'tsx',
  'unzip',
  'uv',
  'uvx',
  'vitest',
  'wget',
  'yarn',
  'zip'
])

function isClearlyProjectLocalCommand(commandLine: string, executable: string | null, args: string[]): boolean {
  const command = executable ?? extractExecutable(commandLine)
  if (!command) return false
  if (looksLikePath(command)) return true
  if (PACKAGE_MANAGER_COMMANDS.has(command)) return true
  if (PROJECT_LOCAL_COMMANDS.has(command)) return true
  if (args.length > 0 && (args[0] === 'run' || args[0] === 'exec') && PACKAGE_MANAGER_COMMANDS.has(command)) return true
  return false
}

function looksLikeShellCommandStep(step: string, cwd?: string): boolean {
  const trimmed = step.trim()
  if (!trimmed) return false
  if (trimmed.startsWith('$ ')) return true

  const parsed = parseCommandLine(trimmed)
  const command = parsed.executable
  if (!command) return false
  if (looksLikePath(command)) return true
  if (KNOWN_SHELL_COMMANDS.has(command)) return true
  if (commandExists(command, cwd)) return true
  if (/^\p{Lu}/u.test(command)) return false
  return /\s--?[A-Za-z0-9][A-Za-z0-9-]*/.test(trimmed)
}

function parseCommandLine(commandLine: string): { executable: string | null; args: string[] } {
  const segment = firstCommandSegment(commandLine)
  const tokens = tokenizeCommand(segment)
  if (tokens.length === 0) return { executable: null, args: [] }

  let index = 0
  while (index < tokens.length) {
    const token = stripQuotes(tokens[index])
    if (!token) {
      index += 1
      continue
    }

    if (token === 'sudo') {
      index = skipSudoOptions(tokens, index + 1)
      continue
    }

    if (token === 'env') {
      index = skipEnvOptions(tokens, index + 1)
      continue
    }

    if (isEnvAssignment(token)) {
      index += 1
      continue
    }

    const args = tokens.slice(index + 1).map(stripQuotes).filter(Boolean)
    return { executable: token, args }
  }

  return { executable: null, args: [] }
}

function firstCommandSegment(commandLine: string): string {
  let inSingle = false
  let inDouble = false
  let escaped = false

  for (let i = 0; i < commandLine.length; i += 1) {
    const char = commandLine[i]

    if (escaped) {
      escaped = false
      continue
    }

    if (char === '\\' && !inSingle) {
      escaped = true
      continue
    }

    if (char === "'" && !inDouble) {
      inSingle = !inSingle
      continue
    }

    if (char === '"' && !inSingle) {
      inDouble = !inDouble
      continue
    }

    if (inSingle || inDouble) continue

    if (char === ';' || char === '|') {
      return commandLine.slice(0, i).trim()
    }

    if (char === '&' && commandLine[i + 1] === '&') {
      return commandLine.slice(0, i).trim()
    }
  }

  return commandLine.trim()
}

function tokenizeCommand(commandLine: string): string[] {
  const matches = commandLine.match(/"[^"]*"|'[^']*'|[^\s]+/g)
  return matches ? matches.map(token => token.trim()).filter(Boolean) : []
}

function stripQuotes(value: string): string {
  if (value.length >= 2) {
    const first = value[0]
    const last = value[value.length - 1]
    if ((first === '"' && last === '"') || (first === "'" && last === "'")) {
      return value.slice(1, -1)
    }
  }
  return value
}

function skipSudoOptions(tokens: string[], startIndex: number): number {
  let index = startIndex
  while (index < tokens.length) {
    const token = stripQuotes(tokens[index])
    if (!token.startsWith('-')) break
    if (requiresOptionValue(token) && index + 1 < tokens.length) {
      index += 2
    } else {
      index += 1
    }
  }
  return index
}

function skipEnvOptions(tokens: string[], startIndex: number): number {
  let index = startIndex
  while (index < tokens.length) {
    const token = stripQuotes(tokens[index])
    if (!token.startsWith('-')) break
    if (requiresOptionValue(token) && index + 1 < tokens.length) {
      index += 2
    } else {
      index += 1
    }
  }
  while (index < tokens.length) {
    const token = stripQuotes(tokens[index])
    if (!isEnvAssignment(token)) break
    index += 1
  }
  return index
}

function requiresOptionValue(option: string): boolean {
  return option === '-u' || option === '-g' || option === '-h' || option === '-p' || option === '-U'
}

function isEnvAssignment(token: string): boolean {
  if (!token.includes('=')) return false
  if (token.startsWith('=')) return false
  const key = token.split('=', 1)[0]
  return /^[A-Za-z_][A-Za-z0-9_]*$/.test(key)
}

function commandExists(command: string, cwd?: string): boolean {
  if (looksLikePath(command)) {
    return isExecutablePath(command, cwd)
  }

  const cacheKey = commandCacheKey(command, cwd)
  const cached = commandExistsCache.get(cacheKey)
  if (cached && isCommandCacheEntryValid(cached)) {
    return cached.value
  }

  const now = Date.now()
  const resolved = findCommandPath(command)
  if (resolved) {
    commandExistsCache.set(cacheKey, { value: true, checkedAt: now, kind: 'path', resolvedPath: resolved })
    return true
  }

  const exists = checkType(command)
  commandExistsCache.set(cacheKey, { value: exists, checkedAt: now, kind: exists ? 'builtin' : 'missing' })
  return exists
}

function looksLikePath(command: string): boolean {
  return command.startsWith('./') || command.startsWith('/') || command.includes('/')
}

function isExecutablePath(command: string, cwd?: string): boolean {
  const resolved = resolveCommandPath(command, cwd)
  return isExecutableFile(resolved)
}

type CommandExistsCacheEntry = {
  value: boolean
  checkedAt: number
  kind: 'path' | 'builtin' | 'missing'
  resolvedPath?: string
}

const commandExistsCache = new Map<string, CommandExistsCacheEntry>()

function commandCacheKey(command: string, cwd?: string): string {
  const envSignature = `${process.env.PATH ?? ''}`
  return `${envSignature}|${cwd ?? ''}|${command}`
}

function isCommandCacheEntryValid(entry: CommandExistsCacheEntry): boolean {
  if (Date.now() - entry.checkedAt > COMMAND_EXISTS_CACHE_TTL_MS) return false
  if (entry.kind === 'path' && entry.resolvedPath) {
    return isExecutableFile(entry.resolvedPath)
  }
  return true
}

function isExecutableFile(commandPath: string): boolean {
  try {
    if (!fs.statSync(commandPath).isFile()) return false
    fs.accessSync(commandPath, fs.constants.X_OK)
    return true
  } catch {
    return false
  }
}

function findCommandPath(command: string): string | null {
  const pathEnv = process.env.PATH ?? ''
  if (!pathEnv) return null
  const dirs = pathEnv.split(path.delimiter).filter(Boolean)
  for (const dir of dirs) {
    const candidate = path.join(dir, command)
    if (isExecutableFile(candidate)) return candidate
  }
  return null
}

function checkType(command: string): boolean {
  return POSIX_SHELL_BUILTINS.has(command)
}

function resolveCommandPath(command: string, cwd?: string): string {
  const expanded = command.startsWith('~')
    ? path.join(homedir(), command.slice(1).replace(/^\/+/, ''))
    : command
  if (path.isAbsolute(expanded)) return expanded
  return path.resolve(cwd ?? process.cwd(), expanded)
}
