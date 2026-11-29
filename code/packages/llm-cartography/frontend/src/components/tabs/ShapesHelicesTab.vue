<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { ensureShapesBundle, store } from '../../composables/useCartographyStore'
import { useLayerScrubber } from '../../composables/useLayerScrubber'
import KpiStrip from '../KpiStrip.vue'
import Interactive3DCloud from '../charts/Interactive3DCloud.vue'
import MultiLineChart from '../charts/MultiLineChart.vue'
import GroupedBarChart from '../charts/GroupedBarChart.vue'

const subMode = ref('filmstrip') // 'filmstrip' (8 unmistakable shapes L0->L24!) | 'eq1' (Shared Helix + 3-LLM Private Errors) | 'vernier'
const filmIdx = ref(0)

const eq1Idx = ref(0)
const errScale = ref(0.55)
const showModel0 = ref(true)
const showModel1 = ref(true)
const showModel2 = ref(true)
const playingDenoise = ref(false)
let denoiseTimer = null

const hoveredInfo = ref(null)

onMounted(() => {
  ensureShapesBundle()
})

// ============================================================================
// MODE 1: ALL-LAYER 3D CRYSTALLIZATION FILMSTRIP (8 UNMISTAKABLE SHAPES!)
// ============================================================================
const filmList = computed(() => store.shapes?.layer_filmstrips || [])
const curFilm = computed(() => filmList.value[filmIdx.value] || null)
const {
  curLayer: filmLayer,
  playing: playingFilm,
  stopAnim: stopFilmAnim,
  togglePlay: toggleFilmPlay,
} = useLayerScrubber(() => (curFilm.value?.n_layers || 25) - 1, { initialLayer: 14 })

function stopTimers() {
  stopFilmAnim()
  if (denoiseTimer) {
    clearInterval(denoiseTimer)
    denoiseTimer = null
  }
  playingDenoise.value = false
}

onBeforeUnmount(stopTimers)

const HUE_CSS_MAP = {
  crimson: '#dc143c',
  scarlet: '#ff2400',
  vermilion: '#e34234',
  orange: '#ff7f00',
  amber: '#ffbf00',
  gold: '#ffd700',
  yellow: '#ffee00',
  chartreuse: '#7fff00',
  lime: '#32cd32',
  emerald: '#10b981',
  teal: '#0d9488',
  cyan: '#06b6d4',
  azure: '#0284c7',
  cobalt: '#2563eb',
  indigo: '#4f46e5',
  violet: '#8b5cf6',
  magenta: '#d946ef',
  rose: '#f43f5e',
}

const filmScene = computed(() => {
  const f = curFilm.value
  if (!f) return { curve: [], points: [], labels: [] }
  const coords = f.xyz_by_layer[filmLayer.value] || f.xyz_by_layer[0] || []
  const step = f.milestone_step || 10
  if (f.connect_curve) {
    const curve = coords.map((xyz, idx) => {
      const lbl = f.labels[idx]
      return {
        x: xyz[0],
        y: xyz[1],
        z: xyz[2],
        label: lbl,
        color: f.id === 'colors_18' ? HUE_CSS_MAP[lbl] : undefined,
        milestone: idx % step === 0 || idx === coords.length - 1,
        detail: `Layer L${filmLayer.value} · (${xyz[0].toFixed(2)}, ${xyz[1].toFixed(2)}, ${xyz[2].toFixed(2)})`,
      }
    })
    return { curve, points: [], labels: [] }
  }
  const points = coords.map((xyz, idx) => ({
    x: xyz[0],
    y: xyz[1],
    z: xyz[2],
    cls: f.groups ? f.groups[idx] : 0,
    label: f.labels[idx],
    milestone: idx % 3 === 0,
    detail: `${f.group_names?.[f.groups?.[idx] ?? 0] || ''} · Layer L${filmLayer.value}`,
  }))
  return { curve: [], points, labels: f.group_names || [] }
})

const nearestDistMatrix = computed(() => {
  const f = curFilm.value
  if (!f || !f.dist_matrices_896d || !Object.keys(f.dist_matrices_896d).length) return null
  const keys = Object.keys(f.dist_matrices_896d).map(Number)
  let bestK = keys[0]
  keys.forEach((k) => {
    if (Math.abs(k - filmLayer.value) < Math.abs(bestK - filmLayer.value)) bestK = k
  })
  return { layer: bestK, mat: f.dist_matrices_896d[String(bestK)] }
})

function distColor(v) {
  // Viridis-like dark blue (close = 0) -> cyan -> bright yellow (far = 1)
  const t = Math.max(0, Math.min(1, v))
  const r = Math.round(20 + 230 * Math.pow(t, 1.5))
  const g = Math.round(25 + 205 * Math.pow(t, 0.85))
  const b = Math.round(95 + 110 * Math.sin(Math.PI * (1 - t * 0.75)))
  return `rgb(${r},${g},${b})`
}

// ============================================================================
// MODE 2: SHARED EQ.(1) 3D HELICES + 3-LLM OUTGOING PRIVATE ERRORS (t: 1 -> 0)
// ============================================================================
const eq1List = computed(() => store.shapes?.eq1_shared_shapes || [])
const curEq1 = computed(() => eq1List.value[eq1Idx.value] || null)
const MODEL_COLS = ['#38bdf8', '#34d399', '#f43f5e']

function toggleDenoisePlay() {
  if (playingDenoise.value) {
    stopTimers()
    return
  }
  errScale.value = 1.0
  playingDenoise.value = true
  denoiseTimer = setInterval(() => {
    if (errScale.value <= 0.02) {
      errScale.value = 0.0
      stopTimers()
      return
    }
    errScale.value = Number(Math.max(0, errScale.value - 0.04).toFixed(2))
  }, 85)
}

const eq1Curve = computed(() => {
  const s = curEq1.value
  if (!s) return []
  const sp = s.spine || []
  const mStep = Math.max(1, Math.round(sp.length / 10))
  return sp.map((xyz, idx) => ({
    x: xyz[0],
    y: xyz[1],
    z: xyz[2],
    label: sp.length === 100 ? String(idx) : s.station_words?.[Math.floor((idx * s.station_words.length) / sp.length)] || `#${idx}`,
    milestone: idx % mStep === 0 || idx === sp.length - 1,
    detail: `Shared Eq.(1) Manifold s(u) · (${xyz[0].toFixed(2)}, ${xyz[1].toFixed(2)}, ${xyz[2].toFixed(2)})`,
  }))
})

const eq1ErrorVectors = computed(() => {
  const s = curEq1.value
  if (!s) return []
  const flags = [showModel0.value, showModel1.value, showModel2.value]
  const out = []
  ;(s.stations_s || []).forEach((stXYZ, sIdx) => {
    flags.forEach((on, mIdx) => {
      if (!on) return
      const eps = s.stations_eps?.[mIdx]?.[sIdx]
      if (!eps) return
      out.push({
        x: stXYZ[0],
        y: stXYZ[1],
        z: stXYZ[2],
        dx: eps[0],
        dy: eps[1],
        dz: eps[2],
        color: MODEL_COLS[mIdx],
        label: `${s.observer_names?.[mIdx] || `Model ${mIdx + 1}`}: "${s.station_words?.[sIdx] || ''}"`,
      })
    })
  })
  return out
})

const eq1Legend = computed(() => {
  const s = curEq1.value
  if (!s || !s.observer_names) return []
  return s.observer_names.map((nm, idx) => ({ label: `ε: ${nm}`, color: MODEL_COLS[idx] }))
})

// ============================================================================
// MODE 3: VERNIER SCREW SCALING & FULL-DIM SHAPE CENSUS
// ============================================================================
const vernierSeries = computed(() => {
  const vs = store.shapes?.helix_vernier?.vernier_scaling
  if (!vs) return []
  return [
    { label: 'Vernier Screw Helix (SE(1+2r))', color: '#34d399', values: vs.vernier_screw_manifold_rmse, width: 2.6 },
    { label: 'Linear Multi-Witness Readout', color: '#38bdf8', values: vs.supervised_mw_linear_rmse, width: 2.0 },
    { label: 'Single-Model PCA + Ridge', color: '#94a3b8', values: vs.single_pca_ridge_rmse, width: 1.8, dashed: true },
    { label: 'Closed Circle Only (Wraparound)', color: '#fbbf24', values: vs.circle_only_wraparound_rmse, width: 1.8, dashed: true },
  ]
})

const helixEmergenceSeries = computed(() => {
  const lw = store.shapes?.helix_vernier?.layerwise_models || {}
  return [
    ['Qwen2.5-0.5B', '#38bdf8'],
    ['SmolLM-135M', '#fbbf24'],
    ['LFM3-1.7B', '#f87171'],
  ]
    .filter(([mk]) => lw[mk])
    .map(([mk, color]) => ({
      label: `${mk} Screw Shift R²`,
      color,
      values: lw[mk].shift_r2_by_layer,
      width: 2.2,
    }))
})

const censusBars = computed(() => {
  const cen = store.shapes?.shape_census || {}
  const shapes = [
    ['3D+ Space-Curve Helix / Twisted Ribbon', '3D Helix / Ribbon', '#a78bfa'],
    ['2D Parabolic / Horseshoe Arch', '2D Parabolic Arch', '#38bdf8'],
    ['3D+ Gated Helical / Rotary Cone', '3D Helical Cone', '#34d399'],
    ['2D Cubic S-Curve / Inflection Wave', '2D Cubic S-Wave', '#fbbf24'],
  ]
  const models = ['SmolLM-135M', 'Qwen2.5-0.5B', 'LFM3-1.7B'].filter((m) => cen[m])
  return {
    groups: models,
    bars: shapes.map(([fullKey, shortLbl, color]) => ({
      label: shortLbl,
      color,
      values: models.map((m) => cen[m]?.dim_pct_by_fine_shape?.[fullKey] || 0),
    })),
  }
})

const kpiItems = computed(() => {
  if (subMode.value === 'filmstrip' && curFilm.value) {
    const f = curFilm.value
    const l = filmLayer.value
    return [
      { value: `Layer L${l} / L${f.n_layers - 1}`, label: f.title.replace(/^\d+\.\s*/, ''), accent: 'var(--accent-sky)' },
      { value: `${f.top3_var_pct_by_layer[l]}%`, label: 'Top-3 Unsupervised Variance', accent: 'var(--accent-emerald)' },
      { value: `${f.torsion_by_layer[l]}`, label: '3D Non-Planar Torsion Ratio (σ₃/Σσ)', accent: 'var(--accent-violet)' },
      { value: f.close_loop ? 'Closed Loop (S¹)' : f.connect_curve ? '3D Screw / Arch' : 'Clustered Sheet', label: 'Manifold Topology', accent: 'var(--accent-amber)' },
      { value: `${f.xyz_by_layer[l]?.length || 0} states`, label: 'Template-Averaged Nodes', accent: 'var(--accent-sky)' },
    ]
  }
  if (subMode.value === 'eq1' && curEq1.value) {
    const s = curEq1.value
    return [
      { value: `C_Eq1 = ${s.c_eq1}`, label: `${s.locus_code} (${s.chr_id})`, accent: 'var(--accent-sky)' },
      { value: `t = ${errScale.value.toFixed(2)}`, label: 'Private Error Scale ||ε_m||', accent: 'var(--accent-amber)' },
      { value: `${s.mean_priv_angle_deg}°`, label: 'Cross-Model ∠(ε_i, ε_j) (~90°)', accent: 'var(--accent-emerald)' },
      { value: `${s.err_to_sig_ratio}×`, label: 'Raw ||ε_m|| / ||s(w)|| Ratio', accent: 'var(--accent-rose)' },
      { value: 'Zero PCA', label: '9B + LFM3 + MiniCPM5 Bridge', accent: 'var(--accent-violet)' },
    ]
  }
  const kt = store.shapes?.helix_vernier?.kurtosis_test || {}
  return [
    { value: '52.3%', label: '3D+ Helices / Ribbons (896D Census)', accent: 'var(--accent-violet)' },
    { value: '18.5%', label: '2D Parabolic / Horseshoe Arches', accent: 'var(--accent-sky)' },
    { value: `κ = ${kt.poe_helix_kappa ?? 1.144} < 2`, label: `Hollow Shell (vs Null ${kt.chaos_null_kappa ?? 1.99})`, accent: 'var(--accent-emerald)' },
    { value: '67.3 → 4.03', label: 'Vernier Screw RMSE (K=1 → 9)', accent: 'var(--accent-amber)' },
    { value: 'No PCA', label: 'Full Ambient Space Partition', accent: 'var(--accent-rose)' },
  ]
})
</script>

<template>
  <div class="workspace-split wide-sidebar">
    <aside class="sidebar-pane">
      <div>
        <h3 class="panel-title">3D Helices, Crowns, Arches &amp; Eq. (1) Tubes</h3>
        <div class="panel-subtitle">Connected 3D manifold trajectories across layers &amp; models</div>
      </div>

      <div class="submode-list">
        <button
          type="button"
          class="submode-btn"
          :class="{ active: subMode === 'filmstrip' }"
          @click="subMode = 'filmstrip'"
        >
          1. All-Layer 3D Shape Crystallization (12-Turn Number Helix, Calendar Crown, 24h Clock, Color Wheel)
        </button>
        <button
          type="button"
          class="submode-btn"
          :class="{ active: subMode === 'eq1' }"
          @click="subMode = 'eq1'"
        >
          2. Shared Eq. (1) 3D Helix + 3-LLM Private Error Collapse (9B · LFM3 · MiniCPM5)
        </button>
        <button
          type="button"
          class="submode-btn"
          :class="{ active: subMode === 'vernier' }"
          @click="subMode = 'vernier'"
        >
          3. Base-10 Vernier Screw Unwrapping &amp; Full-Dim Shape Census
        </button>
      </div>

      <!-- SIDEBAR MODE 1: 8 EMPIRICAL SHAPES + DISTANCE MATRIX -->
      <template v-if="subMode === 'filmstrip' && curFilm">
        <div class="divider" />
        <label class="field-label">Choose Manifold Shape (8 Canonical Geometries)</label>
        <select v-model.number="filmIdx" style="width: 100%">
          <option v-for="(f, idx) in filmList" :key="f.id" :value="idx">
            {{ f.title }}
          </option>
        </select>

        <!-- Full-896D Euclidean Distance Matrix showing Base-10 Diagonal Stripes! -->
        <div v-if="nearestDistMatrix" class="panel-card">
          <div class="panel-header">
            <span class="field-label" style="margin: 0">
              Full-896D Distance Matrix ||h(u)−h(v)||₂ @ L{{ nearestDistMatrix.layer }}
            </span>
          </div>
          <div class="panel-subtitle">
            Notice the parallel dark-blue stripes every <code>Δu = 10, 20, 30</code> — physical base-10 coiling in raw
            896D space (zero projection!):
          </div>
          <svg viewBox="0 0 240 240" class="dist-svg">
            <g v-for="(row, r) in nearestDistMatrix.mat" :key="r">
              <rect
                v-for="(val, c) in row"
                :key="c"
                :x="r * 4"
                :y="c * 4"
                width="4.2"
                height="4.2"
                :fill="distColor(val)"
              />
            </g>
          </svg>
          <div style="display: flex; justify-content: space-between; font-size: 10.5px; color: var(--text-muted)">
            <span>u = 100 … 159</span>
            <span>Dark Blue = Close · Yellow = Far</span>
          </div>
        </div>

        <div v-else class="panel-card" style="font-size: 12px; line-height: 1.5">
          <strong>Scrub Layer L0 → L24:</strong>
          <p style="margin: 5px 0 0; color: var(--text-secondary)">
            All layers are projected through a <strong>single fixed orthonormal 3D subspace</strong>
            <code>W_ref ∈ ℝ^(896×3)</code> (<code>W_ref^T W_ref = I_3</code>). On numbers/years, <code>L0</code> starts
            as a flat collapsed ring on the last digit, then <strong>stretches out like a Slinky spring</strong> into 12
            helical coils as causal self-attention integrates the tens and hundreds digits!
          </p>
        </div>
      </template>

      <!-- SIDEBAR MODE 2: SHARED EQ.(1) HELIX + OUTGOING PRIVATE ERRORS -->
      <template v-else-if="subMode === 'eq1' && curEq1">
        <div class="divider" />
        <label class="field-label">Select Shared Multi-LLM Shape s(w)</label>
        <select v-model.number="eq1Idx" style="width: 100%">
          <option v-for="(s, idx) in eq1List" :key="idx" :value="idx">
            {{ s.label }}
          </option>
        </select>

        <div class="panel-card">
          <div class="field-label">Show Outgoing Observer-Private Error Stalks ε_m(w):</div>
          <label class="chk"><input v-model="showModel0" type="checkbox" /> {{ curEq1.observer_names?.[0] }}</label>
          <label class="chk"><input v-model="showModel1" type="checkbox" /> {{ curEq1.observer_names?.[1] }}</label>
          <label class="chk"><input v-model="showModel2" type="checkbox" /> {{ curEq1.observer_names?.[2] }}</label>
        </div>

        <div class="panel-card" style="font-size: 12px; line-height: 1.5">
          <strong>h_m(w) = A_m s(w) + t · ε_m(w)</strong>
          <p style="margin: 5px 0 0; color: var(--text-secondary)">
            Each colored needle shows an individual LLM's private residual error branching at
            <code>~{{ curEq1.mean_priv_angle_deg }}°</code> off the shared manifold. Drag the
            <strong>Private Noise Slider <code>t: 1 → 0</code></strong> to scrub private noise and reveal the pure
            underlying 3D helix/crown/arch!
          </p>
        </div>
      </template>

      <!-- SIDEBAR MODE 3 -->
      <template v-else>
        <div class="divider" />
        <div class="panel-card" style="font-size: 12px; line-height: 1.55">
          <strong>Why LLMs Pack Quantities into Helices:</strong>
          <p style="margin: 6px 0 0; color: var(--text-secondary)">
            A flat 1D line saturates layer norm, while a single 2D circle wraps around modulo period <code>P</code>. A
            3D+ <strong>Vernier Screw Helix</strong> combines fast base-10 digit coils with slow axial/decade gears,
            achieving <code>RMSE = 4.03</code> across <code>100..999</code> vs <code>63.3</code> for a circle and
            <code>44.6</code> for PCA+Ridge.
          </p>
        </div>
      </template>
    </aside>

    <section class="content-pane">
      <div v-if="store.shapesLoading" class="panel-card">Loading 3D Helices &amp; Crystallization Filmstrips…</div>

      <template v-else-if="store.shapes">
        <KpiStrip :items="kpiItems" />

        <!-- MAIN STAGE MODE 1: ALL-LAYER 3D CRYSTALLIZATION -->
        <template v-if="subMode === 'filmstrip' && curFilm">
          <div class="control-strip">
            <span class="badge sky" style="min-width: 215px">
              Qwen2.5-0.5B Layer L{{ filmLayer }} / L{{ curFilm.n_layers - 1 }}
            </span>
            <input
              v-model.number="filmLayer"
              type="range"
              min="0"
              :max="curFilm.n_layers - 1"
              style="flex: 1"
            />
            <button type="button" class="btn-emerald" @click="toggleFilmPlay">
              {{ playingFilm ? '⏸ Pause' : `▶ Crystallize L0 → L${curFilm.n_layers - 1}` }}
            </button>
          </div>

          <div class="panel-card">
            <div class="panel-header">
              <h3 class="panel-title">{{ curFilm.title }} @ Layer L{{ filmLayer }}</h3>
              <span class="panel-subtitle">Occluding 3D ribbon + perspective floor shadow</span>
            </div>
            <Interactive3DCloud
              :curve-points="filmScene.curve"
              :points="filmScene.points"
              :close-spine="curFilm.close_loop"
              :class-labels="filmScene.labels"
              :height="425"
              @hover="(pt) => (hoveredInfo = pt)"
            />
            <div class="hint-box">
              <template v-if="hoveredInfo">
                <strong style="color: var(--accent-sky)">"{{ hoveredInfo.label }}"</strong> · {{ hoveredInfo.detail }}
              </template>
              <template v-else>
                Drag to orbit the 3D coil, or click <strong>Crystallize L0 → L24</strong> to watch the raw token
                embeddings wind into a 3D helix / closed ring across depth!
              </template>
            </div>
          </div>
        </template>

        <!-- MAIN STAGE MODE 2: SHARED EQ.(1) HELIX + PRIVATE ERROR COLLAPSE -->
        <template v-else-if="subMode === 'eq1' && curEq1">
          <div class="control-strip">
            <span class="badge sky" style="min-width: 225px">
              Private Error Scale t = {{ errScale.toFixed(2) }} ({{ errScale === 0 ? 'Pure Shared Helix s(w)' : 'With Model Errors ε_m' }})
            </span>
            <input v-model.number="errScale" type="range" min="0" max="1" step="0.02" style="flex: 1" />
            <button type="button" class="btn-emerald" @click="toggleDenoisePlay">
              {{ playingDenoise ? '⏸ Pause' : '▶ Collapse Errors onto Helix (t: 1 → 0)' }}
            </button>
          </div>

          <div class="panel-card">
            <div class="panel-header">
              <h3 class="panel-title">{{ curEq1.label }} — Zero-PCA Shared Shape s(w) + Private Stalks ε_m(w)</h3>
              <span class="panel-subtitle">Rainbow tube = Shared s(w) · Needles = 3 LLMs' private errors</span>
            </div>
            <Interactive3DCloud
              :curve-points="curEq1.spine?.length >= 2 ? eq1Curve : []"
              :close-spine="Boolean(curEq1.close_loop)"
              :error-vectors="eq1ErrorVectors"
              :error-scale="errScale"
              :class-labels="eq1Legend"
              :height="425"
              @hover="(pt) => (hoveredInfo = pt)"
            />
            <div class="hint-box">
              <template v-if="hoveredInfo">
                <strong style="color: var(--accent-sky)">Station "{{ hoveredInfo.label }}"</strong> ·
                {{ hoveredInfo.detail }}
              </template>
              <template v-else>
                Click <strong>Collapse Errors onto Helix (t: 1 → 0)</strong> to watch Qwen3.5-9B, LFM3-1.7B, and
                MiniCPM5-2B retract their orthogonal private errors onto the exact same 3D curve!
              </template>
            </div>
          </div>
        </template>

        <!-- MAIN STAGE MODE 3: VERNIER & CENSUS -->
        <template v-else>
          <div class="two-col-grid">
            <div class="panel-card">
              <h3 class="panel-title">Exponential Vernier Screw Unwrapping (K = 1 → 9)</h3>
              <MultiLineChart
                :series="vernierSeries"
                :x-labels="['K=1', 'K=2', 'K=3', 'K=5', 'K=7', 'K=9']"
                :y-min="0"
                :y-max="72"
                x-axis-label="Helical Subspace Dimension K = 1 + 2r"
                y-axis-label="OOD-Template Integer RMSE (Lower = Better)"
                :height="265"
              />
            </div>

            <div class="panel-card">
              <h3 class="panel-title">Layerwise Emergence of SE(1 + 2r) Screw Helices</h3>
              <MultiLineChart
                :series="helixEmergenceSeries"
                :x-labels="['0%', '20%', '40%', '60%', '80%', '100%']"
                :y-min="0.2"
                :y-max="1.0"
                x-axis-label="Relative Network Depth (L0 → L_max)"
                y-axis-label="Shift-Equivariant Screw R²"
                :height="265"
              />
            </div>
          </div>

          <div class="panel-card">
            <h3 class="panel-title">100% Full-Dimension (Zero-PCA) Native Shape Karyotype Census Across Models</h3>
            <GroupedBarChart v-bind="censusBars" :y-max="65" unit="%" :height="235" />
          </div>
        </template>
      </template>
    </section>
  </div>
</template>

<style scoped>
.submode-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.submode-btn {
  justify-content: flex-start;
  text-align: left;
  white-space: normal;
  line-height: 1.35;
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  color: var(--text-secondary);
  font-size: 12px;
  font-weight: 500;
  padding: 8px 11px;
}

.submode-btn.active {
  background: rgba(56, 189, 248, 0.12);
  border-color: var(--accent-sky);
  color: var(--accent-sky);
  font-weight: 650;
}

.divider {
  height: 1px;
  background: var(--border-subtle);
  margin: 4px 0;
}

.dist-svg {
  width: 100%;
  max-width: 220px;
  height: auto;
  margin: 4px auto;
  display: block;
  border: 1px solid var(--border-subtle);
  border-radius: 4px;
}

.chk {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-secondary);
  cursor: pointer;
  margin-top: 4px;
}
</style>
