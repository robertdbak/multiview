<script setup>
import { computed, ref, watch } from 'vue'
import { store } from '../../composables/useCartographyStore'
import { useLayerScrubber } from '../../composables/useLayerScrubber'
import KpiStrip from '../KpiStrip.vue'
import TomogramHeatmap from '../charts/TomogramHeatmap.vue'
import ManifoldScatter from '../charts/ManifoldScatter.vue'
import MultiLineChart from '../charts/MultiLineChart.vue'

const heatModel = ref('qwen')
const curSpaceIdx = ref(0)
const showBookSawtooth = ref(false)
const hoveredPtIdx = ref(-1)

const spaces = computed(() => store.atlas?.spaces || [])
const curSpace = computed(() => spaces.value[curSpaceIdx.value] || null)

function getCurve(sp, mode) {
  if (!sp) return []
  if (mode === 'q9b' && sp.q9b_b64) return sp.q9b_b64
  if (mode === 'lfm' && sp.lfm_b64) return sp.lfm_b64
  return sp.qwen_b64 || []
}

const nStates = computed(() => {
  if (!curSpace.value) return 25
  return getCurve(curSpace.value, heatModel.value).length || 25
})

const { curLayer, playing, togglePlay } = useLayerScrubber(() => nStates.value - 1, { initialLayer: 14 })

watch(curSpaceIdx, () => {
  hoveredPtIdx.value = -1
})

function onHeatSelect({ space, layer }) {
  curSpaceIdx.value = space
  curLayer.value = layer
}

const operatorTag = computed(() => {
  const atlas = store.atlas
  if (!atlas) return ''
  if (heatModel.value === 'q9b' && atlas.q9b_types) return atlas.q9b_types[curLayer.value] || ''
  if (heatModel.value === 'lfm' && atlas.lfm_types) return atlas.lfm_types[curLayer.value] || ''
  return curLayer.value === 0 ? 'embed' : 'full_attention'
})

const qwenMappedLayer = computed(() => {
  const sp = curSpace.value
  if (!sp || !sp.xy_by_layer?.length) return 0
  return Math.min(
    sp.xy_by_layer.length - 1,
    Math.round((curLayer.value * (sp.xy_by_layer.length - 1)) / Math.max(1, nStates.value - 1)),
  )
})

const scatterXY = computed(() => {
  const sp = curSpace.value
  if (!sp || !sp.xy_by_layer?.length) return [[], []]
  return sp.xy_by_layer[qwenMappedLayer.value] || [[], []]
})

const scatterClassNames = computed(() => {
  const sp = curSpace.value
  if (!sp) return []
  const names = []
  sp.cls.forEach((c, i) => {
    if (names[c] === undefined) {
      const raw = sp.labels[i] || `Class ${c + 1}`
      names[c] = raw.split(':')[0]
    }
  })
  return names
})

const kpiItems = computed(() => {
  const sp = curSpace.value
  if (!sp) return []
  const arr = getCurve(sp, heatModel.value)
  let pk = 0
  let birth = -1
  arr.forEach((v, idx) => {
    if (v > arr[pk]) pk = idx
    if (birth < 0 && v >= 0.7) birth = idx
  })
  const qIdx = qwenMappedLayer.value
  const fullVal = heatModel.value === 'q9b' && sp.q9b_f4096 ? sp.q9b_f4096[curLayer.value] : sp.qwen_f896[qIdx]
  return [
    {
      value: (arr[curLayer.value] ?? 0).toFixed(3),
      label: heatModel.value === 'q9b' ? '9B Blind-64D AUROC' : heatModel.value === 'lfm' ? 'LFM3 Blind-64D AUROC' : '0.5B Blind-64D AUROC',
      accent: 'var(--accent-sky)',
    },
    {
      value: (sp.qwen_tch[qIdx] ?? 0).toFixed(3),
      label: '0.5B Solo Adj-TCH',
      accent: 'var(--accent-emerald)',
    },
    {
      value: (fullVal ?? 0).toFixed(3),
      label: heatModel.value === 'q9b' ? '9B Full-4096D ZCA' : '0.5B Full-896D ZCA',
      accent: 'var(--accent-violet)',
    },
    {
      value: `${birth >= 0 ? `L${birth}` : '—'} → L${pk} (${(arr[pk] ?? 0).toFixed(2)})`,
      label: 'Birth → Peak Layer',
      accent: 'var(--accent-amber)',
    },
    {
      value: ((arr[pk] ?? 0) - (arr[arr.length - 1] ?? 0)).toFixed(3),
      label: 'Final Pre-Logit Drop',
      accent: 'var(--accent-rose)',
    },
  ]
})

const lfmShadedBands = computed(() => {
  const types = store.atlas?.lfm_types || []
  const out = []
  types.forEach((op, li) => {
    if (op === 'full_attention') {
      out.push({
        startFrac: Math.max(0, (li - 0.35) / 24),
        widthFrac: 0.7 / 24,
        color: 'rgba(251, 191, 36, 0.13)',
      })
    }
  })
  return out
})

const profileSeries = computed(() => {
  const sp = curSpace.value
  const b343 = store.atlas?.book343 || {}
  if (!sp) return []
  if (showBookSawtooth.value) {
    return [
      ...(b343['Qwen3.5-9B_blind64']
        ? [{ label: 'Qwen3.5-9B Blind-64D', color: '#a78bfa', values: b343['Qwen3.5-9B_blind64'], width: 2.5 }]
        : []),
      { label: 'Qwen2.5-0.5B Blind-64D', color: '#38bdf8', values: b343['Qwen2.5-0.5B_blind64'], width: 2.2 },
      { label: 'LFM3-1.7B Sawtooth', color: '#f87171', values: b343['LFM3-1.7B_blind64'], width: 2.2 },
      { label: 'SmolLM-135M Blind-64D', color: '#34d399', values: b343['SmolLM-135M_blind64'], width: 1.8 },
    ]
  }
  return [
    ...(sp.q9b_b64 ? [{ label: '9B Blind-64D (L0..32)', color: '#a78bfa', values: sp.q9b_b64, width: 2.5 }] : []),
    ...(sp.q9b_f4096 ? [{ label: '9B Full-4096D', color: '#c4b5fd', values: sp.q9b_f4096, width: 1.5, dashed: true }] : []),
    { label: '0.5B Blind-64D (L0..24)', color: '#38bdf8', values: sp.qwen_b64, width: 2.3 },
    { label: '0.5B Solo Adj-TCH', color: '#34d399', values: sp.qwen_tch, width: 1.8 },
    { label: 'LFM3-1.7B Blind-64D', color: '#f87171', values: sp.lfm_b64, width: 1.9 },
    { label: 'SmolLM-135M Blind-64D', color: '#fbbf24', values: sp.smol_b64, width: 1.5 },
  ]
})

const hoverSentence = computed(() => {
  const sp = curSpace.value
  const i = hoveredPtIdx.value
  if (!sp || i < 0 || i >= sp.texts.length) return null
  return { label: sp.labels[i], text: sp.texts[i] }
})
</script>

<template>
  <div class="workspace-split wide-sidebar">
    <!-- Left Sidebar: Interactive Heatmap Tomogram -->
    <aside class="sidebar-pane">
      <div class="panel-header">
        <div>
          <h3 class="panel-title">28 × {{ nStates }} Blind Tomogram</h3>
          <div class="panel-subtitle">Birth-sorted out-of-split AUROC</div>
        </div>
        <select v-model="heatModel">
          <option value="qwen">Qwen2.5-0.5B (L0..24)</option>
          <option value="q9b">Qwen3.5-9B (L0..32)</option>
          <option value="lfm">LFM3-1.7B (Conv/Attn)</option>
        </select>
      </div>

      <TomogramHeatmap
        :spaces="spaces"
        :model-key="heatModel"
        :selected-space="curSpaceIdx"
        :selected-layer="curLayer"
        @select="onHeatSelect"
      />
    </aside>

    <!-- Main Content: Layer Scrubber, KPIs, 2D Manifold & Depth Profile -->
    <section class="content-pane">
      <div class="control-strip">
        <span class="badge sky" style="min-width: 210px">
          Layer L{{ curLayer }} / L{{ nStates - 1 }} · {{ Math.round((100 * curLayer) / Math.max(1, nStates - 1)) }}% ·
          {{ operatorTag }}
        </span>
        <input v-model.number="curLayer" type="range" min="0" :max="nStates - 1" style="flex: 1; min-width: 160px" />
        <button type="button" class="btn-secondary" @click="togglePlay">
          {{ playing ? '⏸ Pause' : `▶ Animate L0 → L${nStates - 1}` }}
        </button>
        <label class="chk-lbl">
          <input v-model="showBookSawtooth" type="checkbox" />
          343w Book Horizon Sawtooth
        </label>
      </div>

      <KpiStrip :items="kpiItems" />

      <div class="two-col-grid">
        <div class="panel-card">
          <div class="panel-header">
            <h3 class="panel-title">{{ curSpace?.title }} — 2D Blind Manifold (0.5B L{{ qwenMappedLayer }})</h3>
            <span class="badge">{{ curSpace?.realm }}</span>
          </div>
          <ManifoldScatter
            :xs="scatterXY[0]"
            :ys="scatterXY[1]"
            :cls="curSpace?.cls || []"
            :class-labels="scatterClassNames"
            :connect-ring="Boolean(curSpace?.id?.includes('ring') || curSpace?.id?.includes('circle'))"
            @hover="(idx) => (hoveredPtIdx = idx)"
          />
          <div class="hint-box">
            <template v-if="hoverSentence">
              <strong style="color: var(--accent-sky)">[{{ hoverSentence.label }}]</strong>
              "{{ hoverSentence.text }}"
            </template>
            <template v-else>
              Hover any point in the scatter cloud to inspect its de-lexicalized sentence and concept pole.
            </template>
          </div>
        </div>

        <div class="panel-card">
          <div class="panel-header">
            <h3 class="panel-title">
              {{ showBookSawtooth ? '343-Word Book Chapter Horizon Sawtooth' : `${curSpace?.title} — Depth Profile` }}
            </h3>
            <span class="panel-subtitle">Gold bands = LFM3 full_attention</span>
          </div>
          <MultiLineChart
            :series="profileSeries"
            :x-labels="['0%', '20%', '40%', '60%', '80%', '100%']"
            :y-min="0.35"
            :y-max="1.03"
            :ref-y="0.5"
            ref-label="Chance (0.50)"
            :cursor-frac="curLayer / Math.max(1, nStates - 1)"
            :shaded-bands="lfmShadedBands"
            x-axis-label="Relative Network Depth (L0 → L_max)"
            y-axis-label="Cross-Validated AUROC"
            :height="310"
          />
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.chk-lbl {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-secondary);
  cursor: pointer;
}
</style>
