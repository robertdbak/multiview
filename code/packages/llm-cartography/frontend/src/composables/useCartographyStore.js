import { reactive } from 'vue'

export const PALETTE = [
  '#38bdf8',
  '#34d399',
  '#fbbf24',
  '#f87171',
  '#a78bfa',
  '#fb923c',
  '#2dd4bf',
  '#f472b6',
  '#a3e635',
  '#60a5fa',
]

export const store = reactive({
  ready: false,
  bootError: null,
  runtimeMode: 'python',
  pythonAvailable: true,
  status: {
    version: '0.2.0',
    multiwitness_backend: 'multiwitness',
    multiwitness_cuda: false,
    live_model_loaded: false,
    live_model_name: null,
    live_device: 'offline',
    live_n_layers: 0,
    prebuilt_lens_models: ['Qwen3.5-9B', 'Qwen2.5-0.5B', 'LFM3-1.7B', 'SmolLM-135M'],
    sink_scrubber_models: ['Qwen3.5-9B', 'Qwen2.5-0.5B', 'LFM3-1.7B', 'SmolLM-135M'],
  },
  selectedModel: 'Qwen2.5-0.5B',
  loadingModel: false,
  pullingModel: false,
  atlas: null,
  shapes: null,
  shapesLoading: false,
  alignment: null,
  alignmentLoading: false,
  registry: null,
  presets: [],
  bookDemos: [],
  toast: null,
})

let toastTimer = null

export function notify(message, kind = 'info') {
  store.toast = { message, kind }
  if (toastTimer) clearTimeout(toastTimer)
  toastTimer = setTimeout(() => {
    store.toast = null
  }, 4200)
}

export async function apiPost(route, payload) {
  const res = await fetch(route, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  const data = await res.json()
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || `HTTP ${res.status}`)
  }
  return data
}

export async function bootstrapStore() {
  try {
    const [stRes, atRes, rgRes] = await Promise.all([
      fetch('/api/status', { cache: 'no-store' }),
      fetch('/api/atlas', { cache: 'no-store' }),
      fetch('/api/registry', { cache: 'no-store' }),
    ])
    if (!stRes.ok || !atRes.ok) {
      throw new Error('Python backend (/api/status) not reachable. Start it with `just ui` or `llm-cartography ui`.')
    }
    const st = await stRes.json()
    const data = await atRes.json()
    if (rgRes.ok) {
      store.registry = await rgRes.json()
    }
    Object.assign(store.status, st)
    if (st.live_model_name) store.selectedModel = st.live_model_name
    store.atlas = data.atlas || { spaces: [], lfm_types: [], q9b_types: [], book343: {} }
    store.presets = data.presets || []
    store.bookDemos = data.book_demos || []
    store.ready = true
  } catch (err) {
    store.bootError = err.message || String(err)
  }
}

export async function loadLiveModel(modelAlias) {
  const target = modelAlias || store.selectedModel
  store.loadingModel = true
  try {
    const data = await apiPost('/api/load_model', { model: target })
    Object.assign(store.status, data.status)
    store.selectedModel = data.status.live_model_name || target
    notify(
      `Loaded ${data.result.loaded} on ${String(data.result.device).toUpperCase()} (${data.result.n_states} states in ${data.result.elapsed_sec}s)`,
      'success',
    )
    return data.result
  } catch (err) {
    notify(`Model load failed: ${err.message}`, 'error')
    throw err
  } finally {
    store.loadingModel = false
  }
}

export async function pullHuggingFaceModel(modelAliasOrRepo) {
  const target = (modelAliasOrRepo || store.selectedModel || '').trim()
  if (!target) {
    notify('Enter a model alias or HuggingFace repo ID (e.g. Qwen/Qwen2.5-1.5B-Instruct)', 'error')
    return null
  }
  store.pullingModel = true
  try {
    const data = await apiPost('/api/pull_model', { model: target })
    Object.assign(store.status, data.status)
    notify(`Pulled ${data.result.repo_id} → local cache (${data.result.elapsed_sec}s)`, 'success')
    return data.result
  } catch (err) {
    notify(`HF pull failed: ${err.message}`, 'error')
    throw err
  } finally {
    store.pullingModel = false
  }
}

export async function ensureLiveModel() {
  if (store.status.live_model_loaded && store.status.live_model_name === store.selectedModel) {
    return
  }
  await loadLiveModel(store.selectedModel)
}

export async function ensureShapesBundle() {
  if (store.shapes || store.shapesLoading) return store.shapes
  store.shapesLoading = true
  try {
    const res = await fetch('/api/shapes', { cache: 'no-store' })
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    store.shapes = await res.json()
    return store.shapes
  } catch (err) {
    notify(`Failed to load 3D shapes bundle: ${err.message}`, 'error')
    return null
  } finally {
    store.shapesLoading = false
  }
}

export async function ensureAlignmentBundle() {
  if (store.alignment || store.alignmentLoading) return store.alignment
  store.alignmentLoading = true
  try {
    const res = await fetch('/api/alignment', { cache: 'no-store' })
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    store.alignment = await res.json()
    return store.alignment
  } catch (err) {
    notify(`Failed to load Alignment Atlas bundle: ${err.message}`, 'error')
    return null
  } finally {
    store.alignmentLoading = false
  }
}

export function downloadJson(data, filename) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}
