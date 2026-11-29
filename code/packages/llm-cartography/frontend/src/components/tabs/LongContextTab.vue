<script setup>
import { computed, ref, watch } from 'vue'
import { apiPost, downloadJson, ensureLiveModel, store } from '../../composables/useCartographyStore'
import KpiStrip from '../KpiStrip.vue'
import MultiLineChart from '../charts/MultiLineChart.vue'
import GroupedBarChart from '../charts/GroupedBarChart.vue'

const atlasMode = ref('horizon128k')
const liveMode = ref(null) // null (atlas), 'horizon', or 'audit'
const passageText = ref('')
const layerInput = ref('')
const running = ref(false)
const errorMsg = ref('')
const liveResult = ref(null)

watch(
  () => store.bookDemos,
  (demos) => {
    if (demos.length && !passageText.value) {
      passageText.value = demos[0].passage.replace(/\{\{[^{}]+\}\}/g, '')
    }
  },
  { immediate: true },
)

function selectAtlasMode(m) {
  atlasMode.value = m
  liveMode.value = null
}

async function runLiveHorizon() {
  errorMsg.value = ''
  running.value = true
  try {
    await ensureLiveModel()
    const payload = { text: passageText.value }
    if (layerInput.value !== '' && layerInput.value !== null) {
      payload.layer = Number(layerInput.value)
    }
    const res = await apiPost('/api/pontryagin_horizon', payload)
    liveResult.value = res.result
    liveMode.value = 'horizon'
  } catch (err) {
    errorMsg.value = err.message
  } finally {
    running.value = false
  }
}

async function runLiveAudit() {
  errorMsg.value = ''
  running.value = true
  try {
    await ensureLiveModel()
    const res = await apiPost('/api/audit_passage', { passage: passageText.value })
    liveResult.value = res.result
    liveMode.value = 'audit'
  } catch (err) {
    errorMsg.value = err.message
  } finally {
    running.value = false
  }
}

const viewSpec = computed(() => {
  const atlas = store.atlas || {}
  const lc8 = atlas.long_context?.models || {}
  const lcu = atlas.ultra_long_128k?.models || {}
  const pmp = atlas.pontryagin_costate?.models || {}
  const intr = atlas.intrinsic_calculus?.models || {}

  if (liveMode.value === 'horizon' && liveResult.value) {
    const r = liveResult.value
    const logDens = r.binned_normalized_density.map((v) => Math.log10(Math.max(v, 1e-5)))
    return {
      kpis: [
        { value: `${r.shannon_effective_horizon_tokens} tok`, label: `H_eff (L${r.layer} · ${r.operator})`, accent: 'var(--accent-sky)' },
        { value: `${(100 * r.primacy_sink_64tok_mass).toFixed(1)}%`, label: 'Opening Sink (<64t)', accent: 'var(--accent-violet)' },
        { value: `${(100 * r.middle_50pct_doc_mass).toFixed(1)}%`, label: 'Middle 50% Interior', accent: 'var(--accent-amber)' },
        { value: `${(100 * r.local_recency_256tok_mass).toFixed(1)}%`, label: 'Local Recency (256t)', accent: 'var(--accent-emerald)' },
        { value: `${r.primacy_vs_middle_density_ratio}×`, label: 'Sink / Mid Density', accent: 'var(--accent-rose)' },
      ],
      leftTitle: `Live Pontryagin Adjoint Co-State Density — ${r.model_name} L${r.layer}`,
      leftChart: {
        series: [{ label: `${r.model_name} L${r.layer} log₁₀(T·p(s))`, color: '#38bdf8', values: logDens, width: 2.3 }],
        xLabels: ['0%', '20%', '40%', '60%', '80%', '100%'],
        yMin: -4.2,
        yMax: 2.4,
        refY: 0,
        refLabel: 'Uniform (0)',
        xAxisLabel: 'Source Position s / T (%) [0% = Opening Sink, 100% = Terminal Query]',
        yAxisLabel: 'log₁₀(T · p_l(T, s))',
      },
      rightType: 'bars',
      rightTitle: `Live Sensitivity Mass Partition (${r.seq_tokens} Tokens · ${r.elapsed_ms} ms)`,
      rightBars: {
        groups: [`${r.model_name} L${r.layer}`],
        bars: [
          { label: 'Sink (<64t)', color: '#a78bfa', values: [100 * r.primacy_sink_64tok_mass] },
          { label: 'Middle 50%', color: '#fbbf24', values: [100 * r.middle_50pct_doc_mass] },
          { label: 'Recency 256t', color: '#34d399', values: [100 * r.local_recency_256tok_mass] },
        ],
      },
    }
  }

  if (liveMode.value === 'audit' && liveResult.value) {
    const r = liveResult.value
    const zMax = Math.max(4.0, ...r.max_layer_manifold_guard_zscore) * 1.12
    return {
      kpis: [
        { value: `${r.seq_tokens} tok`, label: `${r.n_windows} Windows Audited`, accent: 'var(--accent-sky)' },
        { value: `${r.overall_max_manifold_guard_zscore}σ`, label: 'Max ManifoldGuard z', accent: 'var(--accent-rose)' },
        { value: `R² = ${r.sink_entropy_law_mid_layer.r2_law}`, label: 'Sink+Entropy Law Fit', accent: 'var(--accent-emerald)' },
        { value: `${r.mean_sink_norm_removed}`, label: 'SinkScrubber Removed', accent: 'var(--accent-violet)' },
        { value: `${r.elapsed_ms} ms`, label: `${r.model_name} Latency`, accent: 'var(--accent-amber)' },
      ],
      leftTitle: `Live Unsupervised ManifoldGuard Stability (${r.seq_tokens} Tokens)`,
      leftChart: {
        series: [
          { label: `Mid-Layer L${r.mid_layer} Guard z`, color: '#38bdf8', values: r.mid_layer_manifold_guard_zscore, width: 2.3 },
          { label: 'Max-Layer Guard z', color: '#f87171', values: r.max_layer_manifold_guard_zscore, width: 1.9, dashed: true },
        ],
        xLabels: r.window_token_centers.map((t) => `${t}`),
        yMin: -1.5,
        yMax: zMax,
        refY: 3.0,
        refLabel: '3σ OOD Guard',
        xAxisLabel: 'Token Position Window Along Passage',
        yAxisLabel: 'ManifoldGuard Z-Score',
      },
      rightType: 'lines',
      rightTitle: `Live Koopman Step Innovation & Solo-TCH (${r.model_name})`,
      rightChart: {
        series: [
          { label: 'Koopman Innovation (1 − R²)', color: '#a78bfa', values: r.koopman_step_innovation_by_layer.slice(1), width: 2.2 },
          { label: 'Solo Layer-Triad TCH Signal', color: '#34d399', values: r.solo_layer_tch_by_layer.slice(1), width: 2.1 },
        ],
        xLabels: Array.from({ length: r.n_layers - 1 }, (_, i) => `L${i + 1}`),
        yMin: 0,
        yMax: 1.02,
        refY: 0.5,
        refLabel: '0.50',
        xAxisLabel: 'Layer Index (L1 → L_max)',
        yAxisLabel: 'Innovation / Signal Fraction',
      },
    }
  }

  if (atlasMode.value === 'pmp4k') {
    const cfgs = [
      ['Qwen3.5-9B', 'L16', '#a78bfa', '9B L16 FullAttn'],
      ['Qwen2.5-0.5B', 'L14', '#38bdf8', '0.5B L14 Attn'],
      ['LFM3-1.7B', 'L2', '#f87171', 'LFM3 L2 ShortConv'],
      ['SmolLM-135M', 'L15', '#fbbf24', '135M L15 (>2K OOD)'],
    ]
    const series = cfgs.map(([mk, lk, color, label]) => {
      const d = pmp[mk]?.runs?.['4096']?.[lk]?.binned_128_normalized_density || []
      return { label, color, values: d.map((v) => Math.log10(Math.max(v, 1e-5))), width: 2.0 }
    })
    const entries = cfgs.map(([mk, lk]) => pmp[mk]?.runs?.['4096']?.[lk] || {})
    return {
      kpis: [
        { value: '92.2 tok', label: 'Qwen3.5-9B L16 H_eff', accent: 'var(--accent-violet)' },
        { value: '18.6×', label: '9B Sink / Mid Density', accent: 'var(--accent-amber)' },
        { value: '0.00%', label: 'LFM3 L2 Non-Local Mass', accent: 'var(--accent-rose)' },
        { value: '5.8 → 3.8t', label: '0.5B 4K→39K H_eff', accent: 'var(--accent-sky)' },
        { value: 'Exact Autograd', label: 'Zero Planted Needles', accent: 'var(--accent-emerald)' },
      ],
      leftTitle: '4,096-Token Pontryagin Adjoint Co-State Density log₁₀(T · p_l(T, s))',
      leftChart: {
        series,
        xLabels: ['0%', '20%', '40%', '60%', '80%', '100%'],
        yMin: -4.5,
        yMax: 2.4,
        refY: 0,
        refLabel: 'Uniform (0)',
        xAxisLabel: 'Source Position s / T (%) Along Unedited 4,096-Token Article',
        yAxisLabel: 'log₁₀(T · p_l(T, s))',
      },
      rightType: 'bars',
      rightTitle: 'Pontryagin Sensitivity Mass Partition: Primacy Sink vs Interior vs Recency',
      rightBars: {
        groups: ['9B L16', '0.5B L14', 'LFM3 L2', '135M L15'],
        bars: [
          { label: 'Sink (<64t)', color: '#a78bfa', values: entries.map((e) => 100 * (e.primacy_sink_64tok_mass || 0)) },
          { label: 'Mid 50% Doc', color: '#fbbf24', values: entries.map((e) => 100 * (e.middle_50pct_doc_mass || 0)) },
          { label: 'Recency 256t', color: '#34d399', values: entries.map((e) => 100 * (e.local_recency_256tok_mass || 0)) },
        ],
      },
    }
  }

  if (atlasMode.value === 'sinklaw') {
    const qLaw = intr['Qwen3.5-9B']?.sink_scrubber_law || {}
    const lLaw = intr['LFM3-1.7B']?.sink_scrubber_law || {}
    return {
      kpis: [
        { value: 'R² = 0.995', label: '9B Sink+Entropy Law', accent: 'var(--accent-violet)' },
        { value: 'R² = 0.986', label: 'LFM3 Sink+Entropy Law', accent: 'var(--accent-rose)' },
        { value: '96.9%', label: 'Rank-3 Drift Captured', accent: 'var(--accent-emerald)' },
        { value: 'r = 3', label: 'Orthonormal U_sink', accent: 'var(--accent-sky)' },
        { value: 'Zero Lookup', label: 'Exact P_⊥ = I − UUᵀ', accent: 'var(--accent-amber)' },
      ],
      leftTitle: 'Held-Out 256 → 64K Context Drift Before vs After Length-Free SinkScrubber',
      leftChart: {
        series: [
          { label: '9B Raw Drift ||Δμ(t)||₂', color: '#f87171', values: qLaw.heldout_midlayer_raw_drift_64k || [], width: 2.3 },
          { label: '9B After SinkScrubber', color: '#34d399', values: qLaw.heldout_midlayer_project_off_drift_64k || [], width: 2.4 },
          { label: 'LFM3 Raw Drift ||Δμ(t)||₂', color: '#fbbf24', values: lLaw.heldout_midlayer_raw_drift_64k || [], width: 1.9, dashed: true },
          { label: 'LFM3 After SinkScrubber', color: '#38bdf8', values: lLaw.heldout_midlayer_project_off_drift_64k || [], width: 2.0 },
        ],
        xLabels: ['256', '1K', '1.9K', '2.3K', '4K', '8K', '16K', '31K', '64K'],
        yMin: 0,
        yMax: 9.5,
        refY: 0,
        xAxisLabel: 'Token Position Band Along Held-Out Volumes',
        yAxisLabel: 'Mean Drift Norm ||Δμ(t)||₂',
      },
      rightType: 'lines',
      rightTitle: 'Analytical Softmax Sink-Dilution + Entropy Law R² Across Depth',
      rightChart: {
        series: [
          { label: 'Qwen3.5-9B Law R²', color: '#a78bfa', values: qLaw.analytic_law_r2_by_layer || [], width: 2.2 },
          { label: 'LFM3-1.7B Law R²', color: '#f87171', values: lLaw.analytic_law_r2_by_layer || [], width: 2.0 },
        ],
        xLabels: ['0%', '25%', '50%', '75%', '100%'],
        yMin: 0.7,
        yMax: 1.01,
        refY: 0.95,
        refLabel: 'R² = 0.95',
        xAxisLabel: 'Relative Network Depth (L0 → L_max)',
        yAxisLabel: 'Analytical Law Fit R²',
      },
    }
  }

  if (atlasMode.value === 'koopman31k') {
    const serK = [
      ['Qwen3.5-9B', '#a78bfa'],
      ['LFM3-1.7B', '#f87171'],
      ['Qwen2.5-0.5B', '#38bdf8'],
    ].map(([mk, color]) => ({
      label: `${mk} Innovation`,
      color,
      values: (intr[mk]?.manifold_guard_and_innovation?.koopman_step_innovation_31k_by_layer || []).slice(1),
      width: 2.1,
    }))

    const serB = []
    ;[
      ['Qwen3.5-9B', '#a78bfa'],
      ['Qwen2.5-0.5B', '#38bdf8'],
      ['LFM3-1.7B', '#f87171'],
    ].forEach(([mk, color]) => {
      const u3 = lcu[mk]?.u3_belief_revision_31k || {}
      if (u3.late96) serB.push({ label: `${mk} Late-96%`, color, values: u3.late96.updated_role_blind64_curve, width: 2.2 })
      if (u3.mid50) serB.push({ label: `${mk} Mid-50%`, color, values: u3.mid50.updated_role_blind64_curve, width: 1.6, dashed: true })
    })

    return {
      kpis: [
        { value: '0.953', label: '9B Late-96% AUROC', accent: 'var(--accent-violet)' },
        { value: '0.878', label: '9B Mid-50% AUROC', accent: 'var(--accent-sky)' },
        { value: '0.692', label: 'LFM3 Mid-50% AUROC', accent: 'var(--accent-rose)' },
        { value: 'Gates L4/8/12', label: '9B FullAttn Spikes', accent: 'var(--accent-emerald)' },
        { value: '30,720 tok', label: 'Book Context Length', accent: 'var(--accent-amber)' },
      ],
      leftTitle: 'Unsupervised Koopman Step Innovation 1 − R²_OOF(H_{l-1} → H_l) @ 31K',
      leftChart: {
        series: serK,
        xLabels: ['L1', '25%', '50%', '75%', 'L_max'],
        yMin: 0.35,
        yMax: 0.8,
        xAxisLabel: 'Relative Network Depth (L1 → L_max)',
        yAxisLabel: 'Unexplained Step Innovation',
      },
      rightType: 'lines',
      rightTitle: '31K Belief Revision Updated-Role AUROC: Late-96% vs Mid-50%',
      rightChart: {
        series: serB,
        xLabels: ['0%', '25%', '50%', '75%', '100%'],
        yMin: 0.42,
        yMax: 1.02,
        refY: 0.5,
        refLabel: 'Chance (0.50)',
        xAxisLabel: 'Relative Network Depth (L0 → L_max)',
        yAxisLabel: 'Updated-Role Blind-64D AUROC',
      },
    }
  }

  // Default: horizon128k
  const tKeys = ['256', '512', '1024', '1984', '2304', '4096', '8192', '16384', '30720', '36864', '65536', '131072']
  const lbls = tKeys.map((k) => (+k >= 16384 ? `${+k / 1024}K` : k))
  const mDefs = [
    ['Qwen3.5-9B', '#a78bfa'],
    ['Qwen2.5-0.5B', '#38bdf8'],
    ['LFM3-1.7B', '#f87171'],
    ['SmolLM-135M', '#fbbf24'],
  ]
  const hSeries = mDefs.map(([mk, color]) => {
    const xs = []
    const values = []
    tKeys.forEach((tk, idx) => {
      const ent = +tk >= 16384 ? lcu[mk]?.u1_horizon_to_128k?.[tk] : lc8[mk]?.exp1_horizon_scaling?.[tk]
      if (ent) {
        xs.push(idx / (tKeys.length - 1))
        values.push(ent.peak_blind64_auroc)
      }
    })
    return { label: mk, color, xs, values, width: 2.3 }
  })

  const mgSeries = mDefs.map(([mk, color]) => {
    const zm = intr[mk]?.manifold_guard_and_innovation?.manifold_guard_zscore_by_layer_band || []
    const values = zm.length
      ? zm[0].map((_, bi) => Math.log10(Math.max(0.1, Math.max(...zm.map((r) => r[bi])))))
      : []
    return { label: `${mk} log₁₀(z)`, color, values, width: 2.1 }
  })

  return {
    kpis: [
      { value: '1.000', label: '9B @ 128K Peak AUROC', accent: 'var(--accent-violet)' },
      { value: '0.615', label: '0.5B @ 128K (>32K OOD)', accent: 'var(--accent-sky)' },
      { value: '0.525', label: '135M @ 4K (>2K OOD)', accent: 'var(--accent-amber)' },
      { value: '13,401σ', label: '135M ManifoldGuard', accent: 'var(--accent-rose)' },
      { value: '512×', label: '256 → 131,072 Span', accent: 'var(--accent-emerald)' },
    ],
    leftTitle: '512× Context Horizon (256 → 128K Tokens) & 2K / 32K RoPE Cliffs',
    leftChart: {
      series: hSeries,
      xLabels: lbls,
      yMin: 0.45,
      yMax: 1.03,
      refY: 0.5,
      refLabel: 'Chance (0.50)',
      verticalMarkers: [
        { frac: 3.5 / 11, color: '#f59e0b', label: '2K RoPE' },
        { frac: 8.5 / 11, color: '#38bdf8', label: '32K RoPE' },
      ],
      xAxisLabel: 'Sequence Length T (Tokens)',
      yAxisLabel: 'Peak Blind-64D AUROC',
    },
    rightType: 'lines',
    rightTitle: 'Unsupervised ManifoldGuard Off-Manifold Blowup log₁₀(ζ_max)',
    rightChart: {
      series: mgSeries,
      xLabels: ['256', '1K', '1.9K', '2.3K', '4K', '8K', '16K', '31K', '64K'],
      yMin: -1.0,
      yMax: 4.35,
      refY: 0.48,
      refLabel: '3σ Guard',
      xAxisLabel: 'Token Position Band Along Unedited Prose',
      yAxisLabel: 'log₁₀(Max Guard z)',
    },
  }
})
</script>

<template>
  <div class="workspace-split">
    <aside class="sidebar-pane">
      <div>
        <h3 class="panel-title">Prebuilt 256 → 128K Atlas</h3>
        <div class="panel-subtitle">Explore bundled multi-architecture curves offline</div>
      </div>

      <div class="mode-stack">
        <button
          type="button"
          class="mode-btn"
          :class="{ active: !liveMode && atlasMode === 'horizon128k' }"
          @click="selectAtlasMode('horizon128k')"
        >
          1. 512× Horizon (256 → 128K) &amp; RoPE Cliffs
        </button>
        <button
          type="button"
          class="mode-btn"
          :class="{ active: !liveMode && atlasMode === 'pmp4k' }"
          @click="selectAtlasMode('pmp4k')"
        >
          2. 4,096-Token Pontryagin Co-State Kernels
        </button>
        <button
          type="button"
          class="mode-btn"
          :class="{ active: !liveMode && atlasMode === 'sinklaw' }"
          @click="selectAtlasMode('sinklaw')"
        >
          3. Analytical Sink+Entropy Law &amp; SinkScrubber
        </button>
        <button
          type="button"
          class="mode-btn"
          :class="{ active: !liveMode && atlasMode === 'koopman31k' }"
          @click="selectAtlasMode('koopman31k')"
        >
          4. 31K Koopman Innovation &amp; Belief Revision
        </button>
      </div>

      <div class="divider" />

      <div>
        <h3 class="panel-title">Live Unlabeled Passage Diagnostics</h3>
        <div class="panel-subtitle">Zero templates · zero planted needles · zero labels</div>
      </div>

      <textarea
        v-model="passageText"
        rows="7"
        style="width: 100%; resize: vertical"
        placeholder="Paste any raw article, code file, or book chapter..."
      />

      <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px">
        <span class="panel-subtitle">Horizon Layer (optional):</span>
        <input v-model="layerInput" type="number" min="0" max="64" placeholder="auto (mid)" style="width: 115px" />
      </div>

      <div style="display: flex; gap: 8px">
        <button type="button" style="flex: 1" :disabled="running" @click="runLiveHorizon">
          {{ running ? '⏳ Running...' : '⚡ Pontryagin Horizon' }}
        </button>
        <button type="button" class="btn-violet" style="flex: 1" :disabled="running" @click="runLiveAudit">
          {{ running ? '⏳ Running...' : '🔬 Passage Audit' }}
        </button>
      </div>

      <div v-if="errorMsg" class="error-alert">{{ errorMsg }}</div>
    </aside>

    <section class="content-pane">
      <div v-if="liveMode && liveResult" class="control-strip" style="justify-content: space-between">
        <span class="badge live">
          Showing Live {{ liveMode === 'horizon' ? 'Pontryagin Horizon' : 'Passage Dynamics Audit' }}
        </span>
        <div style="display: flex; gap: 8px">
          <button type="button" class="btn-ghost" @click="liveMode = null">← Back to 128K Atlas</button>
          <button type="button" class="btn-ghost" @click="downloadJson(liveResult, `${liveMode}_result.json`)">
            ⬇ Export JSON
          </button>
        </div>
      </div>

      <KpiStrip :items="viewSpec.kpis" />

      <div class="two-col-grid">
        <div class="panel-card">
          <h3 class="panel-title">{{ viewSpec.leftTitle }}</h3>
          <MultiLineChart v-bind="viewSpec.leftChart" :height="310" />
        </div>

        <div class="panel-card">
          <h3 class="panel-title">{{ viewSpec.rightTitle }}</h3>
          <GroupedBarChart
            v-if="viewSpec.rightType === 'bars'"
            v-bind="viewSpec.rightBars"
            :height="310"
          />
          <MultiLineChart
            v-else
            v-bind="viewSpec.rightChart"
            :height="310"
          />
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.mode-stack {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.mode-btn {
  justify-content: flex-start;
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  color: var(--text-secondary);
  font-size: 12px;
  font-weight: 500;
  padding: 8px 11px;
}

.mode-btn.active {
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
</style>
