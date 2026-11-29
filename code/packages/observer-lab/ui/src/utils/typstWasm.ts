/**
 * Client-side WebAssembly Typst compiler (`@myriaddreamin/typst.ts`).
 * Compiles editable `.typ` scientific reports + virtual SVG figures directly into
 * rendered SVG previews and PDF reports inside the browser — no server binary required.
 */

import { $typst } from '@myriaddreamin/typst.ts/dist/esm/contrib/snippet.mjs'
import compilerWasmUrl from '@myriaddreamin/typst-ts-web-compiler/pkg/typst_ts_web_compiler_bg.wasm?url'
import rendererWasmUrl from '@myriaddreamin/typst-ts-renderer/pkg/typst_ts_renderer_bg.wasm?url'

const MAIN_FILE_PATH = '/main.typ'

let initialized = false
let compileQueue: Promise<unknown> = Promise.resolve()

function ensureTypstWasm(): void {
  if (initialized) return
  $typst.setCompilerInitOptions({
    getModule: () => compilerWasmUrl,
  })
  $typst.setRendererInitOptions({
    getModule: () => rendererWasmUrl,
  })
  initialized = true
}

function runSerialized<T>(task: () => Promise<T>): Promise<T> {
  const next = compileQueue.then(task, task)
  compileQueue = next.then(
    () => undefined,
    () => undefined,
  )
  return next
}

async function mountWorkspace(
  mainContent: string,
  virtualFiles?: Record<string, string>,
): Promise<void> {
  await $typst.resetShadow()
  if (virtualFiles) {
    const encoder = new TextEncoder()
    for (const [relPath, content] of Object.entries(virtualFiles)) {
      const normalized = relPath.replace(/^\/+/, '')
      await $typst.mapShadow(`/${normalized}`, encoder.encode(content))
    }
  }
  // Register main source at project root `/main.typ` instead of passing `{ mainContent }`
  // (which `$typst` writes into `/tmp/<rand>.typ`, breaking relative `image("figures/...")` paths).
  await $typst.addSource(MAIN_FILE_PATH, mainContent)
}

export function compileTypstToSvg(
  mainContent: string,
  virtualFiles?: Record<string, string>,
): Promise<string> {
  return runSerialized(async () => {
    ensureTypstWasm()
    await mountWorkspace(mainContent, virtualFiles)
    return await $typst.svg({ mainFilePath: MAIN_FILE_PATH })
  })
}

export function compileTypstToPdf(
  mainContent: string,
  virtualFiles?: Record<string, string>,
): Promise<Uint8Array> {
  return runSerialized(async () => {
    ensureTypstWasm()
    await mountWorkspace(mainContent, virtualFiles)
    const pdfBytes = await $typst.pdf({ mainFilePath: MAIN_FILE_PATH })
    if (!pdfBytes || pdfBytes.length === 0) {
      throw new Error('WebAssembly Typst compiler returned empty PDF bytes.')
    }
    return pdfBytes
  })
}

export function downloadBytes(data: Uint8Array | string, filename: string, mimeType: string): void {
  const blob =
    typeof data === 'string'
      ? new Blob([data], { type: mimeType })
      : new Blob([new Uint8Array(data)], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}
