import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'

function resolveBackendUrl(): string {
  if (process.env.OBSERVER_API_URL) return process.env.OBSERVER_API_URL
  try {
    if (existsSync('/tmp/observer_llm_url.txt')) {
      const u = readFileSync('/tmp/observer_llm_url.txt', 'utf-8').trim()
      if (u.startsWith('http')) return u
    }
  } catch {
    // ignore
  }
  return 'http://127.0.0.1:8791'
}

const backendTarget = resolveBackendUrl()

export default defineConfig({
  plugins: [vue()],
  base: './',
  build: {
    outDir: resolve(__dirname, '../observer_llm/ui_dist'),
    emptyOutDir: true,
  },
  server: {
    port: 0,
    proxy: {
      '/v1': backendTarget,
      '/health': backendTarget,
    },
  },
})
