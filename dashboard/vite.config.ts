import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'

export default defineConfig({
    plugins: [react()],
    resolve: {
        alias: {
            '@': path.resolve(__dirname, './src'),
            '@claude-memory/core': path.resolve(__dirname, '../packages/core/src/index.ts')
        }
    },
    server: {
        host: '0.0.0.0',
        port: 5000,
        proxy: {
            '/api': {
                target: 'http://localhost:3001',
                changeOrigin: true
            }
        },
        fs: {
            allow: [path.resolve(__dirname, '..')]
        }
    }
})
