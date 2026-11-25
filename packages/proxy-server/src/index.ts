import { assertMandatoryInternalSecret, loadProxyServerConfig } from './config.js'
import { createSidecarServer, sanitizeErrorMessage } from './server.js'

const SHUTDOWN_HARD_EXIT_MS = 15_000

export async function main(
  env: Record<string, string | undefined> = process.env
): Promise<void> {
  const config = loadProxyServerConfig(env)
  assertMandatoryInternalSecret(config)
  const server = createSidecarServer(config)

  process.on('unhandledRejection', (reason) => {
    console.error(`[proxy-server] Unhandled promise rejection: ${sanitizeErrorMessage(reason)}`)
  })

  let shuttingDown = false
  const shutdown = async (): Promise<void> => {
    if (shuttingDown) return
    shuttingDown = true
    const forceExitTimer = setTimeout(() => {
      process.exit(0)
    }, SHUTDOWN_HARD_EXIT_MS)
    forceExitTimer.unref?.()
    try {
      await server.stop()
    } finally {
      clearTimeout(forceExitTimer)
      process.exit(0)
    }
  }

  process.on('SIGTERM', () => {
    void shutdown()
  })
  process.on('SIGINT', () => {
    void shutdown()
  })

  await server.start()
}

if (import.meta.main) {
  main().catch((error) => {
    console.error('[proxy-server] Fatal startup error:', error)
    process.exit(1)
  })
}
