<script setup>
import { computed, ref, watch } from 'vue'
import { apiPost, downloadJson, ensureLiveModel, store } from '../../composables/useCartographyStore'
import KpiStrip from '../KpiStrip.vue'
import ManifoldScatter from '../charts/ManifoldScatter.vue'
import Interactive3DCloud from '../charts/Interactive3DCloud.vue'
import MultiLineChart from '../charts/MultiLineChart.vue'

const selectedPresetIdx = ref(0)
const groupCards = ref([])
const isOrdinal = ref(false)
const exactLast = ref(false)
const scrubDrift = ref(true)
const viewDim = ref('3d') // '2d' or '3d'
const running = ref(false)
const errorMsg = ref('')
const result = ref(null)
const curLayer = ref(14)
const hoveredPtIdx = ref(-1)

function loadPreset(idx) {
  const preset = store.presets[idx]
  if (!preset) return
  isOrdinal.value = Boolean(preset.is_ordinal)
  exactLast.value = Boolean(preset.exact_last)
  groupCards.value = Object.entries(preset.groups).map(([name, lines]) => ({
    name,
    text: lines.join('\n'),
  }))
}

watch(
  () => store.presets,
  (list) => {
    if (list.length && !groupCards.value.length) {
      loadPreset(0)
    }
  },
  { immediate: true },
)

function addGroup() {
  groupCards.value.push({
    name: `Class ${groupCards.value.length + 1}`,
    text: '',
  })
}

function removeGroup(idx) {
  if (groupCards.value.length > 2) {
    groupCards.value.splice(idx, 1)
  }
}

async function runScan() {
  errorMsg.value = ''
  const groups = {}
  groupCards.value.forEach((g) => {
    const nm = g.name.trim()
    const lines = g.text
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean)
    if (nm && lines.length) groups[nm] = lines
  })

  running.value = true
  try {
    await ensureLiveModel()
    const res = await apiPost('/api/probe_custom', {
      groups,
      is_ordinal: isOrdinal.value,
      exact_last: exactLast.value,
      compensate_length_drift: scrubDrift.value,
    })
    result.value = res.result
    curLayer.value = res.result.peak_layer
    hoveredPtIdx.value = -1
  } catch (err) {
    errorMsg.value = err.message
  } finally {
    running.value = false
  }
}

const kpiItems = computed(() => {
  const r = result.value
  if (!r) {
    return [
      { value: '—', label: 'Birth Layer (≥0.70)' },
      { value: '—', label: 'Peak Layer & AUROC' },
      { value: '—', label: 'Pre-Logit Drop' },
      { value: '—', label: 'Empirical Geometry' },
      { value: '—', label: 'Live Scan Latency' },
    ]
  }
  return [
    { value: r.birth_layer >= 0 ? `L${r.birth_layer}` : '—', label: 'Birth Layer (≥0.70)', accent: 'var(--accent-sky)' },
    { value: `L${r.peak_layer} (${r.peak_auroc.toFixed(3)})`, label: 'Peak Layer & AUROC', accent: 'var(--accent-emerald)' },
    { value: r.late_drop.toFixed(3), label: 'Final Layer Drop', accent: 'var(--accent-rose)' },
    { value: r.empirical_geometry, label: 'Empirical Geometry', accent: 'var(--accent-violet)' },
    { value: `${r.elapsed_ms} ms`, label: `${r.model_name} Latency`, accent: 'var(--accent-amber)' },
  ]
})

const classLabels = computed(() => {
  const r = result.value
  if (!r) return []
  const out = []
  r.cls.forEach((c, i) => {
    if (out[c] === undefined) out[c] = r.labels[i]
  })
  return out
})

const curveLabels = computed(() => {
  const r = result.value
  if (!r) return []
  return Array.from({ length: r.n_layers }, (_, i) => `L${i}`)
})

const hoverPrompt = computed(() => {
  const r = result.value
  const i = hoveredPtIdx.value
  if (!r || i < 0 || i >= r.texts.length) return null
  return { label: r.labels[i], text: r.texts[i] }
})

const custom3DPoints = computed(() => {
  const r = result.value
  if (!r || !r.xyz_by_layer?.[curLayer.value]) return []
  const [xs, ys, zs] = r.xyz_by_layer[curLayer.value]
  return xs.map((x, idx) => ({
    x,
    y: ys[idx],
    z: zs[idx],
    cls: r.cls[idx],
    label: r.labels[idx],
    detail: r.texts[idx],
    idx,
  }))
})

const custom3DSpine = computed(() => {
  const r = result.value
  if (!r || !r.xyz_by_layer?.[curLayer.value] || r.n_classes < 3) return []
  const [xs, ys, zs] = r.xyz_by_layer[curLayer.value]
  const out = []
  for (let c = 0; c < r.n_classes; c++) {
    const idxs = r.cls.map((v, i) => (v === c ? i : -1)).filter((i) => i >= 0)
    if (!idxs.length) continue
    out.push({
      x: idxs.reduce((s, i) => s + xs[i], 0) / idxs.length,
      y: idxs.reduce((s, i) => s + ys[i], 0) / idxs.length,
      z: idxs.reduce((s, i) => s + zs[i], 0) / idxs.length,
      label: classLabels.value[c] || `C${c + 1}`,
    })
  }
  return out
})
</script>

<template>
  <div class="workspace-split">
    <aside class="sidebar-pane">
      <div class="panel-header">
        <h3 class="panel-title">Custom Concept Prompts</h3>
        <select v-model.number="selectedPresetIdx" @change="loadPreset(selectedPresetIdx)">
          <option v-for="(p, idx) in store.presets" :key="idx" :value="idx">
            {{ p.title }}
          </option>
        </select>
      </div>

      <div class="panel-subtitle">
        Provide ≥2 contrasting or ordered classes (≥2 prompts per class, one per line; zero meta-labels needed).
      </div>

      <div v-for="(grp, idx) in groupCards" :key="idx" class="group-editor">
        <div class="group-editor-hdr">
          <input v-model="grp.name" type="text" placeholder="Class Name" />
          <button v-if="groupCards.length > 2" type="button" class="btn-ghost" @click="removeGroup(idx)">✕</button>
        </div>
        <textarea v-model="grp.text" rows="4" placeholder="One prompt per line..." />
      </div>

      <div class="toggles-row">
        <label><input v-model="scrubDrift" type="checkbox" /> SinkScrubber</label>
        <label><input v-model="isOrdinal" type="checkbox" /> Ordinal 1D</label>
        <label><input v-model="exactLast" type="checkbox" /> Exact Final Token</label>
      </div>

      <div style="display: flex; gap: 8px">
        <button type="button" class="btn-secondary" @click="addGroup">+ Add Class</button>
        <button type="button" style="flex: 1" :disabled="running" @click="runScan">
          {{ running ? '⏳ Scanning All Layers...' : '⚡ Scan All Layers (L0..L_max)' }}
        </button>
      </div>

      <div v-if="errorMsg" class="error-alert">{{ errorMsg }}</div>
    </aside>

    <section class="content-pane">
      <KpiStrip :items="kpiItems" />

      <div v-if="result" class="control-strip">
        <span class="badge sky" style="min-width: 220px">
          Layer L{{ curLayer }} / L{{ result.n_layers - 1 }} · AUROC = {{ result.auroc_curve[curLayer].toFixed(3) }}
        </span>
        <input v-model.number="curLayer" type="range" min="0" :max="result.n_layers - 1" style="flex: 1" />
        <button type="button" class="btn-ghost" @click="downloadJson(result, 'custom_concept_probe.json')">
          ⬇ Export JSON
        </button>
      </div>

      <div v-if="result" class="two-col-grid">
        <div class="panel-card">
          <div class="panel-header">
            <h3 class="panel-title">{{ viewDim === '3d' ? '3D Blind Crystal / Helix' : '2D Blind Manifold' }} @ L{{ curLayer }}</h3>
            <div style="display: flex; gap: 6px; align-items: center">
              <button
                type="button"
                class="btn-ghost"
                :style="viewDim === '3d' ? 'border-color: var(--accent-sky); color: var(--accent-sky)' : ''"
                @click="viewDim = '3d'"
              >
                3D Crystal
              </button>
              <button
                type="button"
                class="btn-ghost"
                :style="viewDim === '2d' ? 'border-color: var(--accent-sky); color: var(--accent-sky)' : ''"
                @click="viewDim = '2d'"
              >
                2D Plane
              </button>
            </div>
          </div>
          <Interactive3DCloud
            v-if="viewDim === '3d' && custom3DPoints.length"
            :points="custom3DPoints"
            :spine-points="custom3DSpine"
            :close-spine="!isOrdinal && result.n_classes >= 4"
            :class-labels="classLabels"
            :height="325"
            @hover="(pt) => (hoveredPtIdx = pt.idx)"
          />
          <ManifoldScatter
            v-else
            :xs="result.xy_by_layer[curLayer][0]"
            :ys="result.xy_by_layer[curLayer][1]"
            :cls="result.cls"
            :class-labels="classLabels"
            :connect-ring="!isOrdinal && result.n_classes >= 4"
            @hover="(idx) => (hoveredPtIdx = idx)"
          />
          <div class="hint-box">
            <template v-if="hoverPrompt">
              <strong style="color: var(--accent-sky)">[{{ hoverPrompt.label }}]</strong>
              "{{ hoverPrompt.text }}"
            </template>
            <template v-else>Hover any point to view its prompt text and class.</template>
          </div>
        </div>

        <div style="display: flex; flex-direction: column; gap: 14px">
          <div class="panel-card">
            <h3 class="panel-title">All-Layer Emergence Curve</h3>
            <MultiLineChart
              :series="[{ label: 'Out-of-Split Blind-64D AUROC', color: '#34d399', values: result.auroc_curve, width: 2.4 }]"
              :x-labels="curveLabels"
              :y-min="0.4"
              :y-max="1.03"
              :ref-y="0.5"
              ref-label="Chance"
              :cursor-frac="curLayer / Math.max(1, result.n_layers - 1)"
              :height="200"
            />
          </div>

          <div class="panel-card">
            <h3 class="panel-title">Top Co-Localized Canonical Spaces (|cos θ_min|)</h3>
            <div class="coloc-list">
              <div v-for="c in result.top_colocalized_spaces.slice(0, 6)" :key="c.id" class="coloc-row">
                <span class="coloc-title" :title="c.title">{{ c.title }}</span>
                <div class="coloc-track">
                  <div class="coloc-fill" :style="{ width: `${Math.min(100, c.cosine * 100).toFixed(1)}%` }" />
                </div>
                <code class="coloc-val">{{ c.cosine.toFixed(3) }}</code>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div v-else class="empty-state">
        <div class="empty-card">
          <h3>Ready to Scan Your Custom Concept Space</h3>
          <p>
            Choose a preset on the left or enter your own contrasting prompt sets, then click
            <strong>Scan All Layers</strong> to measure emergence layer-by-layer and co-localize against the 28-space
            blind atlas.
          </p>
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.group-editor {
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  padding: 9px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.group-editor-hdr {
  display: flex;
  gap: 6px;
}

.group-editor-hdr input {
  flex: 1;
  font-weight: 600;
  color: var(--accent-sky);
}

.group-editor textarea {
  width: 100%;
  resize: vertical;
  font-size: 12px;
}

.toggles-row {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  font-size: 11.5px;
  color: var(--text-secondary);
}
.toggles-row label {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  cursor: pointer;
}

.coloc-list {
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.coloc-row {
  display: grid;
  grid-template-columns: 185px minmax(0, 1fr) 48px;
  align-items: center;
  gap: 10px;
  font-size: 12px;
}

.coloc-title {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text-secondary);
}

.coloc-track {
  height: 8px;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: 999px;
  overflow: hidden;
}

.coloc-fill {
  height: 100%;
  background: linear-gradient(90deg, #0284c7, #34d399);
}

.coloc-val {
  font-family: var(--font-mono);
  color: var(--accent-emerald);
  text-align: right;
}

.empty-state {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
}

.empty-card {
  max-width: 480px;
  text-align: center;
  background: var(--bg-card);
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius-lg);
  padding: 28px;
  color: var(--text-secondary);
}
.empty-card h3 {
  margin-top: 0;
  color: var(--text-primary);
}
</style>
