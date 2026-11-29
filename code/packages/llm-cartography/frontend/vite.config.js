import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import fs from 'node:fs'
import path from 'node:path'

const outDir = path.resolve(__dirname, '../llm_cartography/ui')

function preserveStaticAndModelsPlugin() {
  return {
    name: 'preserve-static-and-web-models',
    buildStart() {
      const assetsPath = path.join(outDir, 'assets')
      if (fs.existsSync(assetsPath)) {
        fs.rmSync(assetsPath, { recursive: true, force: true })
      }
    },
  }
}

export default defineConfig({
  plugins: [vue(), preserveStaticAndModelsPlugin()],
  base: './',
  build: {
    outDir,
    emptyOutDir: false,
    assetsDir: 'assets',
    sourcemap: false,
  },
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8787',
    },
  },
})
