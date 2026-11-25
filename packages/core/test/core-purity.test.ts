import fs from 'fs'
import path from 'path'
import { fileURLToPath } from 'url'
import { describe, expect, it } from 'vitest'

const CORE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const CORE_SRC_DIR = path.join(CORE_ROOT, 'src')

function collectTsFiles(dir: string): string[] {
  const out: string[] = []
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) out.push(...collectTsFiles(full))
    else if (entry.name.endsWith('.ts')) out.push(full)
  }
  return out.sort()
}

const FORBIDDEN_MODULES = new Set([
  'fs',
  'fs/promises',
  'path',
  'os',
  'child_process',
  'crypto',
  'https',
  'http',
  'url',
  'util',
  'stream',
  'events',
  'buffer',
  'net',
  'tls',
  'dns',
  '@anthropic-ai/sdk',
  '@lancedb/lancedb',
  '@modelcontextprotocol/sdk',
  'zod',
  'apache-arrow'
])

describe('@claude-memory/core dependency and runtime purity', () => {
  it('declares zero runtime dependencies and zero devDependencies in package.json', () => {
    const pkgRaw = fs.readFileSync(path.join(CORE_ROOT, 'package.json'), 'utf8')
    const pkg = JSON.parse(pkgRaw) as {
      name?: string
      private?: boolean
      type?: string
      dependencies?: Record<string, string>
      devDependencies?: Record<string, string>
    }

    expect(pkg.name).toBe('@claude-memory/core')
    expect(pkg.private).toBe(true)
    expect(pkg.type).toBe('module')
    expect(Object.keys(pkg.dependencies ?? {})).toEqual([])
    expect(Object.keys(pkg.devDependencies ?? {})).toEqual([])
  })

  it('contains zero Node builtins, SDK imports, process.env, or process.argv reads in src/', () => {
    const files = collectTsFiles(CORE_SRC_DIR)
    expect(files.length).toBeGreaterThan(20)

    const violations: string[] = []
    const importRegex = /(?:import|export)\s+(?:type\s+)?(?:[\s\S]*?)\s+from\s+['"]([^'"]+)['"]|import\s*\(\s*['"]([^'"]+)['"]\s*\)/g

    for (const file of files) {
      const rel = path.relative(CORE_ROOT, file)
      const content = fs.readFileSync(file, 'utf8')

      if (/\bprocess\.env\b/.test(content)) {
        violations.push(`${rel}: references process.env`)
      }
      if (/\bprocess\.argv\b/.test(content)) {
        violations.push(`${rel}: references process.argv`)
      }

      for (const match of content.matchAll(importRegex)) {
        const spec = match[1] ?? match[2]
        if (!spec) continue
        if (spec.startsWith('node:') || FORBIDDEN_MODULES.has(spec)) {
          violations.push(`${rel}: forbidden import "${spec}"`)
        } else if (!spec.startsWith('.')) {
          violations.push(`${rel}: unexpected bare external import "${spec}"`)
        } else {
          if (!spec.endsWith('.js')) {
            violations.push(`${rel}: relative import "${spec}" must use .js extension for NodeNext`)
          }
          const resolved = path.resolve(path.dirname(file), spec.replace(/\.js$/, '.ts'))
          if (!resolved.startsWith(CORE_SRC_DIR + path.sep)) {
            violations.push(`${rel}: relative import "${spec}" escapes packages/core/src`)
          }
        }
      }
    }

    expect(violations).toEqual([])
  })
})
