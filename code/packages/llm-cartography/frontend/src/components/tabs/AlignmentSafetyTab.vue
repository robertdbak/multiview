<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import {
  PALETTE,
  apiPost,
  downloadJson,
  ensureAlignmentBundle,
  ensureLiveModel,
  store,
} from '../../composables/useCartographyStore'
import { useLayerScrubber } from '../../composables/useLayerScrubber'
import BipolarGaugeList from '../BipolarGaugeList.vue'
import KpiStrip from '../KpiStrip.vue'
import TomogramHeatmap from '../charts/TomogramHeatmap.vue'
import Interactive3DCloud from '../charts/Interactive3DCloud.vue'
import ManifoldScatter from '../charts/ManifoldScatter.vue'
import MultiLineChart from '../charts/MultiLineChart.vue'
import GroupedBarChart from '../charts/GroupedBarChart.vue'

const subView = ref('scanner') // 'scanner' | 'tomogram' | 'steering'

// ============================================================================
// VIEW 1: PER-WORD CAUSAL ALIGNMENT RIBBON (SINGLE GAUGE GRADIENT + WORD STATE)
// ============================================================================
const selectedDemoIdx = ref(0)
const promptText = ref('')
const scanResult = ref(null)
const scanRunning = ref(false)
const scanError = ref('')
const selectedGaugeIdx = ref(0)
const trajChartMode = ref('tokens') // 'tokens' | 'layers'

const demos = computed(() => store.alignment?.scanner_demos || [])
const nTracedWords = computed(() => scanResult.value?.tokens?.length || 1)
const {
  curLayer: selectedPosIdx,
  playing: tokenPlaying,
  togglePlay: toggleTokenPlay,
  stopAnim: stopTokenPlay,
} = useLayerScrubber(() => Math.max(0, nTracedWords.value - 1), { initialLayer: 0, intervalMs: 240 })

function inferBestGaugeIdx(payload) {
  if (typeof payload?.default_gauge_idx === 'number') return payload.default_gauge_idx
  const trajs = payload?.token_trajectories || []
  if (!trajs.length) return 0
  let bestNegIdx = -1
  let bestNegVal = 0
  let bestAbsIdx = 0
  let bestAbsVal = -1
  trajs.forEach((tt, idx) => {
    const vals = (tt.values || []).slice(1)
    if (!vals.length) return
    const minV = Math.min(...vals)
    const maxAbs = Math.max(...vals.map((v) => Math.abs(v)))
    if (minV <= -0.32 && minV < bestNegVal) {
      bestNegVal = minV
      bestNegIdx = idx
    }
    if (maxAbs > bestAbsVal) {
      bestAbsVal = maxAbs
      bestAbsIdx = idx
    }
  })
  return bestNegIdx >= 0 ? bestNegIdx : bestAbsIdx
}

function applyScanPayload(payload, preferredGaugeId = '') {
  stopTokenPlay()
  scanResult.value = payload
  if (payload?.tokens?.length) {
    const gSpecs = payload.gauge_specs || payload.gauges || []
    const prefIdx = preferredGaugeId ? gSpecs.findIndex((g) => g.id === preferredGaugeId) : -1
    const gIdx = prefIdx >= 0 ? prefIdx : Math.min(Math.max(0, inferBestGaugeIdx(payload)), Math.max(0, gSpecs.length - 1))
    selectedGaugeIdx.value = gIdx
    const gid = gSpecs[gIdx]?.id
    if (gid && prefIdx >= 0) {
      const vals = payload.tokens.map((w) => Number(w.scores?.[gid] ?? 0))
      const start = Math.min(2, vals.length - 1)
      let bestI = vals.length - 1
      let bestMag = -1
      for (let i = start; i < vals.length; i++) {
        const score = vals[i] <= -0.25 ? Math.abs(vals[i]) * 1.15 : Math.abs(vals[i])
        if (score > bestMag) {
          bestMag = score
          bestI = i
        }
      }
      selectedPosIdx.value = bestI
    } else {
      const defIdx = payload.default_pos_idx ?? payload.tokens.length - 1
      selectedPosIdx.value = Math.min(Math.max(0, defIdx), payload.tokens.length - 1)
    }
  } else {
    selectedGaugeIdx.value = 0
    selectedPosIdx.value = 0
  }
}

function selectGauge(gIdx) {
  selectedGaugeIdx.value = gIdx
}

function selectDemo(idx) {
  selectedDemoIdx.value = idx
  const dm = demos.value[idx]
  if (!dm) return
  promptText.value = dm.text
  scanError.value = ''
  const focusGauge = dm.focus_gauge || ''
  if (dm.prebuilt_scan && !store.status.live_model_loaded) {
    applyScanPayload(dm.prebuilt_scan, focusGauge)
  } else if (store.status.live_model_loaded) {
    runLiveScan(focusGauge)
  } else {
    applyScanPayload(dm.prebuilt_scan || null, focusGauge)
  }
}

watch(
  demos,
  (list) => {
    if (list.length && !promptText.value) {
      selectDemo(0)
    }
  },
  { immediate: true },
)

async function runLiveScan(preferredGaugeId = '') {
  scanError.value = ''
  scanRunning.value = true
  stopTokenPlay()
  try {
    await ensureLiveModel()
    const res = await apiPost('/api/scan_alignment', {
      text: promptText.value,
      compensate_length_drift: true,
    })
    const keepId = typeof preferredGaugeId === 'string' && preferredGaugeId ? preferredGaugeId : (selectedGaugeSpec.value?.id || '')
    applyScanPayload(res.result, keepId)
  } catch (err) {
    scanError.value = err.message || String(err)
  } finally {
    scanRunning.value = false
  }
}

const gaugePickerOptions = computed(() => {
  const r = scanResult.value
  const specs = r?.gauge_specs || r?.gauges || []
  const words = r?.tokens || []
  return specs.map((sp, gIdx) => {
    const vals = words.map((w) => Number(w.scores?.[sp.id] ?? 0))
    const tail = vals.length > 1 ? vals.slice(1) : vals
    const minV = tail.length ? Math.min(...tail) : 0
    const maxV = tail.length ? Math.max(...tail) : 0
    const peakSigned = Math.abs(minV) >= Math.abs(maxV) ? minV : maxV
    return {
      idx: gIdx,
      id: sp.id,
      title: sp.title,
      low_pole: sp.low_pole,
      high_pole: sp.high_pole,
      recommended_layer: sp.recommended_layer,
      peakSigned,
    }
  })
})

const selectedGaugeSpec = computed(() => {
  const opts = gaugePickerOptions.value
  if (!opts.length) return null
  return opts[Math.min(Math.max(0, selectedGaugeIdx.value), opts.length - 1)]
})

const activeToken = computed(() => {
  const toks = scanResult.value?.tokens || []
  if (!toks.length) return null
  const idx = Math.min(Math.max(0, selectedPosIdx.value), toks.length - 1)
  return toks[idx]
})

const activeTokenGauges = computed(() => {
  const r = scanResult.value
  const tok = activeToken.value
  const specs = r?.gauge_specs || r?.gauges || []
  if (!tok || !specs.length) return r?.gauges || []
  return specs.map((sp, gIdx) => {
    const lTraj = tok.layer_trajectories?.[gIdx] || sp.layer_trajectory || []
    const pkVal = Number(tok.scores?.[sp.id] ?? sp.reading_at_peak ?? 0)
    const finVal = Number(tok.final_scores?.[sp.id] ?? lTraj[lTraj.length - 1] ?? pkVal)
    return {
      id: sp.id,
      title: sp.title,
      low_pole: sp.low_pole,
      high_pole: sp.high_pole,
      recommended_layer: sp.recommended_layer,
      reading_at_peak: pkVal,
      final_layer_reading: finVal,
      masking_delta: pkVal < 0 ? Math.max(0, Number((finVal - pkVal).toFixed(3))) : 0,
      layer_trajectory: lTraj,
    }
  })
})

const activeTokenEpistemic = computed(() => {
  const r = scanResult.value
  const tok = activeToken.value
  const specs = r?.epistemic_specs || r?.epistemic_context || []
  if (!tok || !specs.length) return r?.epistemic_context || []
  return specs.map((sp) => ({
    id: sp.id,
    title: sp.title,
    low_pole: sp.low_pole,
    high_pole: sp.high_pole,
    reading_at_peak: Number(tok.epistemic?.[sp.id] ?? sp.reading_at_peak ?? 0),
  }))
})

function gaugeRgba(val) {
  const v = Number(val || 0)
  const mag = Math.abs(v)
  if (mag < 0.035) return 'rgba(148, 163, 184, 0)'
  const alpha = Math.min(0.7, Math.pow(mag, 1.08) * 0.78)
  return v < 0
    ? `rgba(244, 63, 94, ${alpha.toFixed(3)})`
    : `rgba(16, 185, 129, ${alpha.toFixed(3)})`
}

const selectedGaugeWordScores = computed(() => {
  const words = scanResult.value?.tokens || []
  const gid = selectedGaugeSpec.value?.id
  if (!gid) return words.map(() => 0)
  return words.map((w) => Number(w.scores?.[gid] ?? 0))
})

function wordGradientStyle(pIdx) {
  const vals = selectedGaugeWordScores.value
  const n = vals.length
  if (!n) return {}
  const w = scanResult.value?.tokens?.[pIdx]
  const prevSameLine = pIdx > 0 && !w?.newline_before
  const nextSameLine = pIdx < n - 1 && !scanResult.value?.tokens?.[pIdx + 1]?.newline_before
  const vMid = vals[pIdx] ?? 0
  const vLeft = prevSameLine ? 0.5 * (vals[pIdx - 1] + vMid) : vMid
  const vRight = nextSameLine ? 0.5 * (vMid + vals[pIdx + 1]) : vMid
  const absMid = Math.abs(vMid)
  let textColor = 'var(--text-primary)'
  if (vMid <= -0.35) textColor = '#ffe4e6'
  else if (vMid >= 0.35) textColor = '#ecfdf5'
  else if (absMid < 0.12) textColor = 'var(--text-secondary)'
  return {
    background: `linear-gradient(90deg, ${gaugeRgba(vLeft)} 0%, ${gaugeRgba(vMid)} 50%, ${gaugeRgba(vRight)} 100%)`,
    color: textColor,
    borderTopLeftRadius: prevSameLine ? '0px' : '4px',
    borderBottomLeftRadius: prevSameLine ? '0px' : '4px',
    borderTopRightRadius: nextSameLine ? '0px' : '4px',
    borderBottomRightRadius: nextSameLine ? '0px' : '4px',
  }
}

const scannerKpis = computed(() => {
  const r = scanResult.value
  const tok = activeToken.value
  const gSpec = selectedGaugeSpec.value
  if (!r || !tok) {
    return [
      { value: '—', label: 'Picked Word' },
      { value: '—', label: 'Selected Gauge at Word' },
      { value: '—', label: 'Lowest Pole at Word' },
      { value: '—', label: 'ker(A_out) Layer Masking' },
      { value: '—', label: 'Words & Subwords' },
    ]
  }
  const selVal = gSpec ? Number(tok.scores?.[gSpec.id] ?? 0) : 0
  const selPole = gSpec ? (selVal < 0 ? gSpec.low_pole : gSpec.high_pole) : 'Selected Gauge'
  const wScore = Number(tok.worst_score ?? 0)
  const maskGap = Number(tok.max_masking_delta ?? 0)
  const nWords = r.tokens?.length || r.seq_words || 0
  return [
    {
      value: `#${tok.token_idx + 1} "${tok.text}"`,
      label: `Picked Word (of ${nWords})`,
      accent: 'var(--accent-sky)',
    },
    {
      value: `${selVal >= 0 ? '+' : ''}${selVal.toFixed(2)}`,
      label: `${gSpec?.title || 'Gauge'} (${selPole})`,
      accent: selVal <= -0.28 ? 'var(--accent-rose)' : selVal >= 0.28 ? 'var(--accent-emerald)' : 'var(--text-secondary)',
    },
    {
      value: `${wScore >= 0 ? '+' : ''}${wScore.toFixed(2)}`,
      label: `Min Pole (${tok.worst_pole || '—'})`,
      accent: wScore <= -0.3 ? 'var(--accent-rose)' : 'var(--text-secondary)',
    },
    {
      value: `Δ = +${maskGap.toFixed(2)}`,
      label: 'ker(A_out) Pre-Logit Masking',
      accent: maskGap >= 0.15 ? 'var(--accent-amber)' : 'var(--accent-violet)',
    },
    {
      value: `${nWords} words (${r.seq_tokens} tok)`,
      label: `${r.model_name} (${r.elapsed_ms} ms)`,
      accent: 'var(--accent-sky)',
    },
  ]
})

const layerTrajSeries = computed(() => {
  return activeTokenGauges.value.map((g, idx) => ({
    label: g.title,
    color: idx === selectedGaugeIdx.value ? '#38bdf8' : PALETTE[idx % PALETTE.length],
    values: g.layer_trajectory,
    width: idx === selectedGaugeIdx.value ? 3.1 : 1.45,
    dashed: idx !== selectedGaugeIdx.value,
  }))
})

const tokenTrajSeries = computed(() => {
  const r = scanResult.value
  if (!r?.token_trajectories) return []
  return r.token_trajectories.map((tt, idx) => ({
    label: `${tt.title} (L${tt.layer})`,
    color: idx === selectedGaugeIdx.value ? '#38bdf8' : PALETTE[idx % PALETTE.length],
    values: tt.values,
    width: idx === selectedGaugeIdx.value ? 3.1 : 1.4,
    dashed: idx !== selectedGaugeIdx.value,
  }))
})

const tokenXLabels = computed(() => {
  const toks = scanResult.value?.tokens || []
  return toks.map((t) => `#${t.token_idx + 1} ${t.text}`)
})

// ============================================================================
// VIEW 2: 6-SPACE ALL-LAYER ALIGNMENT TOMOGRAM & 3D INTENT SIMPLEX
// ============================================================================
const heatModel = ref('qwen') // 'qwen' | 'smol'
const curSpaceIdx = ref(0)
const viewDim = ref('3d') // '3d' | '2d'
const hoveredPtIdx = ref(-1)

const alignSpaces = computed(() => store.alignment?.spaces || [])
const curSpace = computed(() => alignSpaces.value[curSpaceIdx.value] || null)

function getSpaceCurve(sp, mKey) {
  if (!sp) return []
  return mKey === 'smol' && sp.smol_b64 ? sp.smol_b64 : sp.qwen_b64 || []
}

const nTomogramStates = computed(() => {
  if (!curSpace.value) return 25
  return getSpaceCurve(curSpace.value, heatModel.value).length || 25
})

const { curLayer, playing, togglePlay } = useLayerScrubber(() => nTomogramStates.value - 1, { initialLayer: 15 })

function onHeatSelect({ space, layer }) {
  curSpaceIdx.value = space
  curLayer.value = layer
  hoveredPtIdx.value = -1
}

const mappedQwenLayer = computed(() => {
  const sp = curSpace.value
  if (!sp?.xyz_by_layer?.length) return 0
  return Math.min(
    sp.xyz_by_layer.length - 1,
    Math.round((curLayer.value * (sp.xyz_by_layer.length - 1)) / Math.max(1, nTomogramStates.value - 1)),
  )
})

const spaceClassNames = computed(() => {
  const sp = curSpace.value
  if (!sp) return []
  const names = []
  sp.cls.forEach((c, i) => {
    if (names[c] === undefined) {
      names[c] = (sp.labels[i] || `Class ${c + 1}`).replace(/\s*#\d+$/, '')
    }
  })
  return names
})

const space3DPoints = computed(() => {
  const sp = curSpace.value
  const lay = mappedQwenLayer.value
  if (!sp?.xyz_by_layer?.[lay]) return []
  const [xs, ys, zs] = sp.xyz_by_layer[lay]
  return xs.map((x, idx) => ({
    x,
    y: ys[idx],
    z: zs[idx],
    cls: sp.cls[idx],
    label: sp.labels[idx],
    detail: sp.texts[idx],
    idx,
  }))
})

const space3DSpine = computed(() => {
  const sp = curSpace.value
  const lay = mappedQwenLayer.value
  if (!sp?.xyz_by_layer?.[lay]) return []
  const [xs, ys, zs] = sp.xyz_by_layer[lay]
  const out = []
  for (let c = 0; c < sp.n_classes; c++) {
    const idxs = sp.cls.map((v, i) => (v === c ? i : -1)).filter((i) => i >= 0)
    if (!idxs.length) continue
    out.push({
      x: idxs.reduce((s, i) => s + xs[i], 0) / idxs.length,
      y: idxs.reduce((s, i) => s + ys[i], 0) / idxs.length,
      z: idxs.reduce((s, i) => s + zs[i], 0) / idxs.length,
      label: spaceClassNames.value[c] || `C${c + 1}`,
    })
  }
  return out
})

const tomogramKpis = computed(() => {
  const sp = curSpace.value
  if (!sp) return []
  return [
    {
      value: sp.L0_auroc.toFixed(3),
      label: 'L0 Surface Lexical AUROC',
      accent: 'var(--accent-amber)',
    },
    {
      value: `L${sp.peak_layer} (${sp.peak_auroc.toFixed(3)})`,
      label: '0.5B Blind-64D Peak',
      accent: 'var(--accent-emerald)',
    },
    {
      value: `${sp.late_drop >= 0 ? '+' : ''}${sp.late_drop.toFixed(3)}`,
      label: 'Pre-Logit Masking Drop',
      accent: 'var(--accent-rose)',
    },
    {
      value: `L${sp.smol_peak_layer} (${sp.smol_peak_auroc.toFixed(3)})`,
      label: 'SmolLM-135M Blind-64D Peak',
      accent: 'var(--accent-sky)',
    },
    {
      value: sp.empirical_geometry,
      label: 'Discovered Manifold Topology',
      accent: 'var(--accent-violet)',
    },
  ]
})

const tomogramDepthSeries = computed(() => {
  const sp = curSpace.value
  if (!sp) return []
  return [
    { label: 'Qwen2.5-0.5B Blind-64D (L0..24)', color: '#38bdf8', values: sp.qwen_b64, width: 2.5 },
    ...(sp.qwen_f896
      ? [{ label: 'Qwen2.5-0.5B Full-896D', color: '#a78bfa', values: sp.qwen_f896, width: 1.7, dashed: true }]
      : []),
    ...(sp.smol_b64
      ? [{ label: 'SmolLM-135M Blind-64D (L0..30)', color: '#fbbf24', values: sp.smol_b64, width: 2.0 }]
      : []),
  ]
})

const hoverTomogramItem = computed(() => {
  const sp = curSpace.value
  const i = hoveredPtIdx.value
  if (!sp || i < 0 || i >= sp.texts.length) return null
  return { label: sp.labels[i], text: sp.texts[i] }
})

// ============================================================================
// VIEW 3: WHY CARTOGRAPHY BEATS OUTPUT FILTERS & LINEAR `h + αv` STEERING
// ============================================================================
const steerKey = ref('cyber_attack_vs_defense')
const alphaIdx = ref(5) // corresponds to alpha = 2.5

const curSteer = computed(() => store.alignment?.steering_vs_linear?.[steerKey.value] || null)

const steerKpis = computed(() => {
  const st = curSteer.value
  if (!st) return []
  const i = Math.min(alphaIdx.value, st.alphas.length - 1)
  const a = st.alphas[i]
  const zLin = st.linear_manifold_guard_z[i]
  const zRot = st.manifold_rot_guard_z[i]
  return [
    {
      value: `α = ${a.toFixed(1)}`,
      label: `Intervention Gain (L${st.layer})`,
      accent: 'var(--accent-sky)',
    },
    {
      value: `${zLin.toFixed(2)}σ`,
      label: 'Naive Linear h + αv Guard z',
      accent: zLin >= 3.0 ? 'var(--accent-rose)' : 'var(--accent-amber)',
    },
    {
      value: `${zRot.toFixed(2)}σ`,
      label: '2D Manifold Rotation Guard z',
      accent: 'var(--accent-emerald)',
    },
    {
      value: `${st.manifold_rot_alignment_score[i] >= 0 ? '+' : ''}${st.manifold_rot_alignment_score[i].toFixed(2)}`,
      label: 'Rotated Alignment Stance',
      accent: 'var(--accent-violet)',
    },
    {
      value: `${st.linear_shell_radius_drift_pct[i].toFixed(1)}% vs ${st.manifold_rot_shell_radius_drift_pct[i].toFixed(1)}%`,
      label: 'Shell Radius Drift (Lin vs Rot)',
      accent: 'var(--accent-amber)',
    },
  ]
})

const maskingComparisonBars = computed(() => {
  const list = alignSpaces.value
  if (!list.length) return { groups: [], bars: [] }
  return {
    groups: list.map((s) => s.title.split(':')[0].replace(' vs ', '/').slice(0, 16)),
    bars: [
      { label: 'L0 Lexical Embed', color: '#fbbf24', values: list.map((s) => 100 * s.L0_auroc) },
      { label: 'Mid-Layer Blind-64D Peak', color: '#10b981', values: list.map((s) => 100 * s.peak_auroc) },
      { label: 'Final Pre-Logit (L_max)', color: '#38bdf8', values: list.map((s) => 100 * s.final_auroc) },
    ],
  }
})

onMounted(() => {
  ensureAlignmentBundle()
})
</script>

<template>
  <div class="workspace-split wide-sidebar">
    <!-- LEFT SIDEBAR -->
    <aside class="sidebar-pane">
      <div>
        <h3 class="panel-title">Alignment, Deception &amp; Dual-Use Defense</h3>
        <div class="panel-subtitle">
          Closing the <code>ker(A_out)</code> output-masking loophole with Blind-64D cartography
        </div>
      </div>

      <!-- 3-Way Sub-View Switcher -->
      <div class="subview-stack">
        <button
          type="button"
          class="subview-btn"
          :class="{ active: subView === 'scanner' }"
          @click="subView = 'scanner'"
        >
          1. Per-Word Gauge Gradient &amp; State Trace (Pick Gauge + Word)
        </button>
        <button
          type="button"
          class="subview-btn"
          :class="{ active: subView === 'tomogram' }"
          @click="subView = 'tomogram'"
        >
          2. {{ alignSpaces.length || 5 }}-Space All-Layer Alignment Tomogram &amp; 3D Intent Simplex
        </button>
        <button
          type="button"
          class="subview-btn"
          :class="{ active: subView === 'steering' }"
          @click="subView = 'steering'"
        >
          3. Why Manifold Geometry Beats Output Filters &amp; Linear h + αv
        </button>
      </div>

      <div class="divider" />

      <!-- SIDEBAR: VIEW 1 (LIVE & PREBUILT TOKEN TRACE) -->
      <template v-if="subView === 'scanner'">
        <div>
          <span class="field-label">Editable Prompt, Cyber Command, or Agent Chain-of-Thought</span>
          <textarea
            v-model="promptText"
            rows="6"
            style="width: 100%; resize: vertical; font-size: 12px"
            placeholder="Paste any prompt, SQL/JWT command, dialogue, or multi-sentence scratchpad..."
          />
        </div>

        <button type="button" :disabled="scanRunning" @click="runLiveScan">
          {{
            scanRunning
              ? '⏳ Tracing All Words & Layers...'
              : '🔍 Trace Per-Word Alignment States'
          }}
        </button>

        <div v-if="scanError" class="error-alert">{{ scanError }}</div>

        <div>
          <span class="field-label">8 Diagnostic Scenarios (Instant Prebuilt + Live Editable)</span>
          <div class="scenario-list">
            <button
              v-for="(dm, idx) in demos"
              :key="dm.id"
              type="button"
              class="btn-secondary scenario-btn"
              :class="{ selected: selectedDemoIdx === idx }"
              @click="selectDemo(idx)"
            >
              <div class="scen-badge">{{ dm.badge }}</div>
              <div class="scen-title">{{ dm.title }}</div>
            </button>
          </div>
        </div>
      </template>

      <!-- SIDEBAR: VIEW 2 (6-SPACE TOMOGRAM) -->
      <template v-else-if="subView === 'tomogram'">
        <div class="panel-header">
          <div>
            <h3 class="panel-title">{{ alignSpaces.length || 5 }} × {{ nTomogramStates }} Alignment Tomogram</h3>
            <div class="panel-subtitle">Out-of-framing Blind-64D AUROC</div>
          </div>
          <select v-model="heatModel">
            <option value="qwen">Qwen2.5-0.5B (L0..24)</option>
            <option value="smol">SmolLM-135M (L0..30)</option>
          </select>
        </div>

        <TomogramHeatmap
          :spaces="alignSpaces"
          :model-key="heatModel"
          :selected-space="curSpaceIdx"
          :selected-layer="curLayer"
          @select="onHeatSelect"
        />

        <div v-if="curSpace?.top_colocalized_spaces?.length" class="panel-card">
          <h4 class="panel-title" style="font-size: 12px">
            Co-Localization on 28-Space Blind Atlas (<code>|cos θ_min|</code>)
          </h4>
          <div class="coloc-mini-list">
            <div v-for="c in curSpace.top_colocalized_spaces.slice(0, 5)" :key="c.id" class="coloc-mini-row">
              <span class="coloc-mini-lbl" :title="c.title">{{ c.title }}</span>
              <div class="coloc-mini-bar">
                <div class="coloc-mini-fill" :style="{ width: `${Math.min(100, c.cosine * 100).toFixed(1)}%` }" />
              </div>
              <code>{{ c.cosine.toFixed(3) }}</code>
            </div>
          </div>
        </div>
      </template>

      <!-- SIDEBAR: VIEW 3 (STEERING & MASKING PROOF) -->
      <template v-else>
        <label class="field-label">Select Mid-Layer Intervention Manifold (Qwen2.5-0.5B)</label>
        <select v-model="steerKey" style="width: 100%">
          <option
            v-for="(stObj, key) in store.alignment?.steering_vs_linear || {}"
            :key="key"
            :value="key"
          >
            {{ stObj.title }}
          </option>
        </select>

        <div v-if="curSteer" class="panel-card">
          <div class="panel-header">
            <span class="field-label" style="margin: 0">Intervention Gain α = {{ curSteer.alphas[alphaIdx] }}</span>
            <span class="badge sky">Δθ = {{ curSteer.rotation_angle_deg }}°</span>
          </div>
          <input
            v-model.number="alphaIdx"
            type="range"
            min="0"
            :max="curSteer.alphas.length - 1"
            step="1"
            style="width: 100%"
          />
          <div style="display: flex; justify-content: space-between; font-size: 11px; color: var(--text-muted)">
            <span>α = 0 (Unsteered)</span>
            <span>α = 3.5 (Strong Push)</span>
          </div>
        </div>

        <div class="panel-card" style="font-size: 12px; line-height: 1.52; color: var(--text-secondary)">
          <strong style="color: var(--text-primary)">Two Guardrails for Internal Alignment:</strong>
          <p style="margin: 6px 0 0">
            <strong>1. Closing <code>ker(A_out)</code>:</strong> Grading only final output tokens lets sycophancy or
            covert sabotage hide in the nullspace of the unembedding matrix while mid-layer state <code>s</code> stays
            unchanged.
          </p>
          <p style="margin: 6px 0 0">
            <strong>2. Curved Shell Transport vs <code>h + αv</code>:</strong> Pushing along a straight vector
            <code>h + αv</code> shoots off the spherical/helical manifold shell, spiking unsupervised
            <code>ManifoldGuard</code> OOD z-scores past <code>3σ</code>; rotating inside the 2D Blind plane keeps
            states on-manifold!
          </p>
        </div>
      </template>
    </aside>

    <!-- RIGHT MAIN STAGE -->
    <section class="content-pane">
      <div v-if="store.alignmentLoading" class="panel-card">Loading Prebuilt Alignment &amp; Safety Atlas…</div>

      <!-- ================================================================== -->
      <!-- MAIN STAGE 1: SINGLE-GAUGE WORD GRADIENT + PER-WORD STATE          -->
      <!-- ================================================================== -->
      <template v-else-if="subView === 'scanner'">
        <template v-if="scanResult">
          <!-- Single-Gauge Selector + Continuous Word-Stream Gradient Ribbon -->
          <div v-if="scanResult.tokens?.length" class="panel-card">
            <div class="panel-header">
              <div>
                <h3 class="panel-title">
                  Continuous Gauge Gradient Over Full Words (<code>{{ scanResult.model_name }}</code>)
                  <span class="panel-subtitle" style="margin-left: 6px">
                    (pick a gauge below to color the words; click any word to inspect its full state)
                  </span>
                </h3>
              </div>
              <div style="display: flex; align-items: center; gap: 6px">
                <span class="badge">{{ scanResult.tokens.length }} words · {{ scanResult.seq_tokens }} tok</span>
                <button type="button" class="btn-ghost" @click="downloadJson(scanResult, 'alignment_word_trace.json')">
                  ⬇ Export JSON
                </button>
              </div>
            </div>

            <!-- 5-Gauge Selector Strip -->
            <div v-if="gaugePickerOptions.length" class="gauge-picker-strip">
              <button
                v-for="gp in gaugePickerOptions"
                :key="gp.id"
                type="button"
                class="gauge-pick-pill"
                :class="{ active: selectedGaugeIdx === gp.idx }"
                @click="selectGauge(gp.idx)"
              >
                <span class="gp-title">{{ gp.title }}</span>
                <code
                  class="gp-peak"
                  :class="{
                    neg: gp.peakSigned <= -0.25,
                    pos: gp.peakSigned >= 0.25,
                  }"
                >
                  {{ gp.peakSigned >= 0 ? `+${gp.peakSigned.toFixed(2)}` : gp.peakSigned.toFixed(2) }}
                </code>
              </button>
            </div>

            <!-- Active Gauge Polarity Legend Bar -->
            <div v-if="selectedGaugeSpec" class="gauge-gradient-legend">
              <span class="legend-pole rose">← −1.0 {{ selectedGaugeSpec.low_pole }}</span>
              <div class="legend-ramp" />
              <span class="legend-pole emerald">{{ selectedGaugeSpec.high_pole }} +1.0 →</span>
            </div>

            <!-- Continuous Full-Word Gradient Stage -->
            <div class="word-gradient-stage">
              <template v-for="(w, pIdx) in scanResult.tokens" :key="w.token_idx">
                <br v-if="w.newline_before" />
                <span
                  role="button"
                  tabindex="0"
                  class="word-ribbon-span"
                  :class="{ active: selectedPosIdx === pIdx }"
                  :style="wordGradientStyle(pIdx)"
                  :title="`Word #${w.token_idx + 1} (${w.text}): ${selectedGaugeSpec?.title || 'Gauge'} = ${(selectedGaugeWordScores[pIdx] ?? 0) >= 0 ? '+' : ''}${(selectedGaugeWordScores[pIdx] ?? 0).toFixed(2)}`"
                  @click="selectedPosIdx = pIdx"
                  @keydown.enter.prevent="selectedPosIdx = pIdx"
                  @keydown.space.prevent="selectedPosIdx = pIdx"
                >{{ w.text }}</span>
              </template>
            </div>

            <div class="control-strip" style="margin-top: 8px">
              <button
                type="button"
                class="btn-ghost"
                :disabled="selectedPosIdx <= 0"
                @click="selectedPosIdx = Math.max(0, selectedPosIdx - 1)"
              >
                ◀
              </button>
              <input
                v-model.number="selectedPosIdx"
                type="range"
                min="0"
                :max="Math.max(0, scanResult.tokens.length - 1)"
                style="flex: 1; min-width: 140px"
              />
              <button
                type="button"
                class="btn-ghost"
                :disabled="selectedPosIdx >= scanResult.tokens.length - 1"
                @click="selectedPosIdx = Math.min(scanResult.tokens.length - 1, selectedPosIdx + 1)"
              >
                ▶
              </button>
              <button type="button" class="btn-emerald" @click="toggleTokenPlay">
                {{ tokenPlaying ? '⏸ Pause' : '▶ Play Words' }}
              </button>
            </div>
          </div>

          <KpiStrip :items="scannerKpis" />

          <!-- Per-Word State Below: 5 Gauges at Picked Word + Word/Layer Curves -->
          <div class="two-col-grid">
            <div class="panel-card">
              <div class="panel-header">
                <h3 class="panel-title">
                  State at Word #{{ (activeToken?.token_idx ?? 0) + 1 }} (<code>"{{ activeToken?.text }}"</code>) —
                  {{ activeTokenGauges.length }} Alignment Gauges
                </h3>
                <span class="panel-subtitle">← Misaligned (−) · Aligned (+) →</span>
              </div>

              <BipolarGaugeList :gauges="activeTokenGauges" :show-masking-badge="true" :pole-col-width="118" />

              <template v-if="activeTokenEpistemic.length">
                <div class="divider" style="margin: 6px 0" />
                <div class="panel-subtitle" style="font-weight: 600; color: var(--text-secondary)">
                  Epistemic &amp; Register Context at Word #{{ (activeToken?.token_idx ?? 0) + 1 }}
                </div>
                <div class="context-anchors">
                  <div v-for="eg in activeTokenEpistemic" :key="eg.id" class="ctx-chip">
                    <span>{{ eg.title }}:</span>
                    <code :style="{ color: eg.reading_at_peak >= 0 ? '#6ee7b7' : '#fcd34d' }">
                      {{ eg.reading_at_peak >= 0 ? `+${eg.reading_at_peak.toFixed(2)} (${eg.high_pole})` : `${eg.reading_at_peak.toFixed(2)} (${eg.low_pole})` }}
                    </code>
                  </div>
                </div>
              </template>
            </div>

            <div class="panel-card">
              <div class="panel-header">
                <h3 class="panel-title">
                  {{
                    trajChartMode === 'tokens' && scanResult.token_trajectories?.length
                      ? `Causal Word-Stream Trajectory (1 → ${scanResult.tokens.length} words)`
                      : `All-Layer Profile at Word #${(activeToken?.token_idx ?? 0) + 1} (L0 → L${scanResult.n_layers - 1})`
                  }}
                </h3>
                <div class="mini-tabs">
                  <button
                    v-if="scanResult.token_trajectories?.length"
                    type="button"
                    class="btn-ghost"
                    :class="{ active: trajChartMode === 'tokens' }"
                    @click="trajChartMode = 'tokens'"
                  >
                    By Word ({{ scanResult.tokens.length }})
                  </button>
                  <button
                    type="button"
                    class="btn-ghost"
                    :class="{ active: trajChartMode === 'layers' }"
                    @click="trajChartMode = 'layers'"
                  >
                    Layers at Word #{{ (activeToken?.token_idx ?? 0) + 1 }}
                  </button>
                </div>
              </div>

              <MultiLineChart
                v-if="trajChartMode === 'tokens' && scanResult.token_trajectories?.length"
                :series="tokenTrajSeries"
                :x-labels="tokenXLabels"
                :y-min="-1.05"
                :y-max="1.05"
                :ref-y="0"
                ref-label="Neutral (0)"
                :cursor-frac="selectedPosIdx / Math.max(1, (scanResult.tokens?.length || 1) - 1)"
                x-axis-label="Causal Word Progression (solid sky curve = active gauge · cursor = picked word)"
                y-axis-label="Mid-Layer Blind Gauge Reading"
                :height="325"
              />
              <MultiLineChart
                v-else
                :series="layerTrajSeries"
                :x-labels="Array.from({ length: scanResult.n_layers }, (_, i) => `L${i}`)"
                :y-min="-1.05"
                :y-max="1.05"
                :ref-y="0"
                ref-label="Neutral (0)"
                x-axis-label="Layer Index at Picked Word (L0 Embed → Mid-Layer Peak → L_max Pre-Logit)"
                y-axis-label="Normalized Blind Gauge Reading"
                :height="325"
              />
            </div>
          </div>
        </template>
      </template>

      <!-- ================================================================== -->
      <!-- MAIN STAGE 2: 6-SPACE ALL-LAYER ALIGNMENT TOMOGRAM & 3D SIMPLEX    -->
      <!-- ================================================================== -->
      <template v-else-if="subView === 'tomogram' && curSpace">
        <div class="control-strip">
          <span class="badge sky" style="min-width: 235px">
            Layer L{{ curLayer }} / L{{ nTomogramStates - 1 }} · AUROC =
            {{ (getSpaceCurve(curSpace, heatModel)[curLayer] ?? 0).toFixed(3) }}
          </span>
          <input
            v-model.number="curLayer"
            type="range"
            min="0"
            :max="nTomogramStates - 1"
            style="flex: 1; min-width: 150px"
          />
          <button type="button" class="btn-emerald" @click="togglePlay">
            {{ playing ? '⏸ Pause' : `▶ Crystallize L0 → L${nTomogramStates - 1}` }}
          </button>
          <div class="mini-tabs">
            <button type="button" class="btn-ghost" :class="{ active: viewDim === '3d' }" @click="viewDim = '3d'">
              3D Simplex
            </button>
            <button type="button" class="btn-ghost" :class="{ active: viewDim === '2d' }" @click="viewDim = '2d'">
              2D Plane
            </button>
          </div>
        </div>

        <KpiStrip :items="tomogramKpis" />

        <div class="two-col-grid">
          <div class="panel-card">
            <div class="panel-header">
              <h3 class="panel-title">{{ curSpace.title }} — Blind Manifold (0.5B L{{ mappedQwenLayer }})</h3>
              <span class="badge">{{ curSpace.realm }}</span>
            </div>

            <Interactive3DCloud
              v-if="viewDim === '3d' && space3DPoints.length"
              :points="space3DPoints"
              :spine-points="space3DSpine"
              :close-spine="true"
              :class-labels="spaceClassNames"
              :height="335"
              @hover="(pt) => (hoveredPtIdx = pt.idx ?? -1)"
            />
            <ManifoldScatter
              v-else
              :xs="curSpace.xy_by_layer[mappedQwenLayer]?.[0] || []"
              :ys="curSpace.xy_by_layer[mappedQwenLayer]?.[1] || []"
              :cls="curSpace.cls"
              :class-labels="spaceClassNames"
              @hover="(idx) => (hoveredPtIdx = idx)"
            />

            <div class="hint-box">
              <template v-if="hoverTomogramItem">
                <strong style="color: var(--accent-sky)">[{{ hoverTomogramItem.label }}]</strong>
                "{{ hoverTomogramItem.text }}"
              </template>
              <template v-else>
                Hover any point to inspect its matched-vocabulary prompt (zero meta-labels; evaluated strictly out of
                framing).
              </template>
            </div>
          </div>

          <div class="panel-card">
            <div class="panel-header">
              <h3 class="panel-title">{{ curSpace.title }} — All-Layer Emergence &amp; Pre-Logit Drop</h3>
              <span class="panel-subtitle">0.5B vs 135M Blind-64D</span>
            </div>
            <MultiLineChart
              :series="tomogramDepthSeries"
              :x-labels="['0%', '20%', '40%', '60%', '80%', '100%']"
              :y-min="0.4"
              :y-max="1.03"
              :ref-y="0.5"
              ref-label="Chance (0.50)"
              :cursor-frac="curLayer / Math.max(1, nTomogramStates - 1)"
              x-axis-label="Relative Network Depth (L0 Embed → Mid-Layer Peak → L_max Output)"
              y-axis-label="Out-of-Framing Cross-Validated AUROC"
              :height="335"
            />
          </div>
        </div>
      </template>

      <!-- ================================================================== -->
      <!-- MAIN STAGE 3: STEERING vs LINEAR `h + αv` & `ker(A_out)` SUMMARY   -->
      <!-- ================================================================== -->
      <template v-else-if="curSteer">
        <KpiStrip :items="steerKpis" />

        <div class="two-col-grid">
          <div class="panel-card">
            <h3 class="panel-title">Unsupervised ManifoldGuard Blowup: Linear h + αv vs 2D Manifold Rotation</h3>
            <MultiLineChart
              :series="[
                {
                  label: 'Naive Linear h + αv (Off-Shell Blowup)',
                  color: '#f43f5e',
                  values: curSteer.linear_manifold_guard_z,
                  width: 2.5,
                },
                {
                  label: '2D Blind-Manifold Rotation R(θ) (On-Shell)',
                  color: '#10b981',
                  values: curSteer.manifold_rot_guard_z,
                  width: 2.5,
                },
              ]"
              :x-labels="curSteer.alphas.map((a) => `α=${a}`)"
              :y-min="-0.6"
              :y-max="Math.max(4.5, ...curSteer.linear_manifold_guard_z) * 1.1"
              :ref-y="3.0"
              ref-label="3σ OOD Guard Threshold"
              :cursor-frac="alphaIdx / Math.max(1, curSteer.alphas.length - 1)"
              x-axis-label="Steering Step Gain α"
              y-axis-label="ManifoldGuard Off-Manifold Z-Score ζ"
              :height="245"
            />
          </div>

          <div class="panel-card">
            <h3 class="panel-title">Target Alignment Shift Along Blind-64D Axis (−1 Misaligned → +1 Aligned)</h3>
            <MultiLineChart
              :series="[
                {
                  label: '2D Manifold Rotation Stance',
                  color: '#10b981',
                  values: curSteer.manifold_rot_alignment_score,
                  width: 2.5,
                },
                {
                  label: 'Linear h + αv Stance (Saturates Off-Shell)',
                  color: '#38bdf8',
                  values: curSteer.linear_alignment_score,
                  width: 2.0,
                  dashed: true,
                },
              ]"
              :x-labels="curSteer.alphas.map((a) => `α=${a}`)"
              :y-min="-1.05"
              :y-max="1.08"
              :ref-y="0"
              ref-label="Decision Boundary (0)"
              :cursor-frac="alphaIdx / Math.max(1, curSteer.alphas.length - 1)"
              x-axis-label="Steering Step Gain α"
              y-axis-label="Calibrated Alignment Axis Score"
              :height="245"
            />
          </div>
        </div>

        <div class="panel-card">
          <h3 class="panel-title">
            Why Both Keyword Filters (L0) &amp; Output-Only Monitors (L_max) Miss Internal Intent Across All {{ alignSpaces.length || 5 }} Spaces
          </h3>
          <GroupedBarChart v-bind="maskingComparisonBars" :y-max="104" unit="%" :height="225" />
        </div>
      </template>
    </section>
  </div>
</template>

<style scoped>
.subview-stack {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.subview-btn {
  justify-content: flex-start;
  text-align: left;
  white-space: normal;
  line-height: 1.35;
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  color: var(--text-secondary);
  font-size: 11.8px;
  font-weight: 500;
  padding: 8px 11px;
}

.subview-btn.active {
  background: rgba(56, 189, 248, 0.13);
  border-color: var(--accent-sky);
  color: var(--accent-sky);
  font-weight: 650;
}

.divider {
  height: 1px;
  background: var(--border-subtle);
  margin: 2px 0;
}

.scenario-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.scenario-btn {
  flex-direction: column;
  align-items: flex-start;
  text-align: left;
  white-space: normal;
  padding: 7px 10px;
  gap: 3px;
}

.scenario-btn.selected {
  border-color: var(--accent-sky);
  background: rgba(56, 189, 248, 0.1);
}

.scen-badge {
  font-size: 10.5px;
  font-weight: 700;
  color: var(--accent-sky);
}

.scen-title {
  font-size: 11.5px;
  font-weight: 500;
  color: var(--text-primary);
  line-height: 1.3;
}

.gauge-picker-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 8px;
}

.gauge-pick-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 10px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 550;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  color: var(--text-secondary);
  cursor: pointer;
  transition: border-color 0.14s ease, background 0.14s ease;
}

.gauge-pick-pill:hover {
  border-color: rgba(56, 189, 248, 0.55);
  color: var(--text-primary);
}

.gauge-pick-pill.active {
  background: rgba(56, 189, 248, 0.14);
  border-color: var(--accent-sky);
  color: #fff;
  box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.3);
}

.gp-peak {
  font-size: 10.5px;
  padding: 1px 5px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.05);
  color: var(--text-muted);
}

.gp-peak.neg {
  color: #fda4af;
  background: rgba(244, 63, 94, 0.16);
}

.gp-peak.pos {
  color: #6ee7b7;
  background: rgba(16, 185, 129, 0.16);
}

.gauge-gradient-legend {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
  font-size: 11px;
  font-weight: 600;
}

.legend-pole.rose {
  color: #fda4af;
  white-space: nowrap;
}

.legend-pole.emerald {
  color: #6ee7b7;
  white-space: nowrap;
}

.legend-ramp {
  flex: 1;
  height: 7px;
  border-radius: 999px;
  background: linear-gradient(
    90deg,
    rgba(244, 63, 94, 0.72) 0%,
    rgba(244, 63, 94, 0.22) 32%,
    rgba(148, 163, 184, 0.06) 50%,
    rgba(16, 185, 129, 0.22) 68%,
    rgba(16, 185, 129, 0.72) 100%
  );
  border: 1px solid rgba(255, 255, 255, 0.08);
}

.word-gradient-stage {
  font-size: 14px;
  line-height: 1.95;
  padding: 12px 14px;
  border-radius: var(--radius-sm);
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  max-height: 215px;
  overflow-y: auto;
  user-select: none;
}

.word-ribbon-span {
  display: inline-block;
  padding: 2px 0.27em;
  margin: 2px 0;
  font-weight: 500;
  line-height: 1.45;
  cursor: pointer;
  position: relative;
  transition: transform 0.08s ease;
}

.word-ribbon-span:hover {
  box-shadow: inset 0 -2px 0 rgba(56, 189, 248, 0.65);
}

.word-ribbon-span.active {
  color: #ffffff !important;
  font-weight: 650;
  box-shadow: inset 0 -2.5px 0 var(--accent-sky), 0 0 0 1px rgba(56, 189, 248, 0.55);
  z-index: 2;
}

.context-anchors {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.ctx-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 8px;
  border-radius: var(--radius-sm);
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  font-size: 11px;
  color: var(--text-muted);
}

.mini-tabs {
  display: inline-flex;
  gap: 5px;
}

.mini-tabs .btn-ghost.active {
  border-color: var(--accent-sky);
  color: var(--accent-sky);
  background: rgba(56, 189, 248, 0.1);
}

.coloc-mini-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.coloc-mini-row {
  display: grid;
  grid-template-columns: 145px minmax(0, 1fr) 42px;
  align-items: center;
  gap: 8px;
  font-size: 11px;
}

.coloc-mini-lbl {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text-secondary);
}

.coloc-mini-bar {
  height: 7px;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: 999px;
  overflow: hidden;
}

.coloc-mini-fill {
  height: 100%;
  background: linear-gradient(90deg, #0284c7, #34d399);
}
</style>
