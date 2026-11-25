import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vitest/config'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

export default defineConfig({
  resolve: {
    alias: {
      '@claude-memory/core': path.resolve(__dirname, 'packages/core/src/index.ts')
    }
  },
  test: {
    globals: false,
    globalSetup: ['./test/global-setup.ts'],
    testTimeout: 120000,
    hookTimeout: 60000,
    include: ['test/**/*.test.ts', 'src/**/*.test.ts', 'packages/core/test/**/*.test.ts'],
    fileParallelism: false,
    sequence: {
      shuffle: false
    },
    // Suppress console output during tests (reduces noise from [claude-memory] logs)
    silent: true
  }
})
