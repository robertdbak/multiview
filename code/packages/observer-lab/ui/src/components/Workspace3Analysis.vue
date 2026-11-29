<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  NAlert,
  NButton,
  NCard,
  NDataTable,
  NEmpty,
  NFlex,
  NGi,
  NGrid,
  NSelect,
  NSlider,
  NSpace,
  NStatistic,
  NTag,
  NText,
} from 'naive-ui'
import EChartBox from '@/components/EChartBox.vue'
import FoldableSection from '@/components/FoldableSection.vue'
import { useLabStore } from '@/composables/useLabStore'

const { report, darkMode, activeStep, busy, interventionResult, runDoIntervention } = useLabStore()

const doNode = ref<string>('')
const doValue = ref<number>(2.0)

watch(
  () => report.value?.structure_summary,
  (st) => {
    if (st && st.nodes.length > 0 && !st.nodes.includes(doNode.value)) {
      doNode.value = st.nodes[0]
    }
  },
  { immediate: true },
)

// 1. Predicted vs Actual scatter colored by 2-axis OOD status
const predScatterOption = computed(() => {
  const ev = report.value?.eval_preview
  if (!ev || ev.kind !== 'regression') return null
  const actual: number[] = ev.actual ?? []
  const pred: number[] = ev.predicted ?? []
  const rFlag: boolean[] = ev.regime_flag ?? []
  const cFlag: boolean[] = ev.conflict_flag ?? []
  const normalPts: [number, number][] = []
  const regimePts: [number, number][] = []
  const conflictPts: [number, number][] = []
  let lo = Infinity
  let hi = -Infinity
  for (let i = 0; i < actual.length; i++) {
    lo = Math.min(lo, actual[i], pred[i])
    hi = Math.max(hi, actual[i], pred[i])
    if (cFlag[i]) conflictPts.push([actual[i], pred[i]])
    else if (rFlag[i]) regimePts.push([actual[i], pred[i]])
    else normalPts.push([actual[i], pred[i]])
  }
  return {
    tooltip: { trigger: 'item', formatter: (p: any) => `${p.seriesName}<br/>Actual: ${p.data[0]}<br/>Pred: ${p.data[1]}` },
    legend: { bottom: 0 },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 56, right: 20, top: 20, bottom: 44 },
    xAxis: { type: 'value', name: `Actual (${ev.target_name})`, scale: true },
    yAxis: { type: 'value', name: 'Predicted', scale: true },
    series: [
      { name: 'Ideal y=x', type: 'line', showSymbol: false, lineStyle: { type: 'dashed', color: '#94a3b8' }, data: [[lo, lo], [hi, hi]] },
      { name: 'Normal', type: 'scatter', symbolSize: 7, itemStyle: { color: '#2563eb', opacity: 0.78 }, data: normalPts },
      { name: 'Extreme State (Regime OOD)', type: 'scatter', symbolSize: 9, itemStyle: { color: '#f59e0b' }, data: regimePts },
      { name: 'Observer Disagreement', type: 'scatter', symbolSize: 10, itemStyle: { color: '#ef4444' }, data: conflictPts },
    ],
  }
})

// 2. Missing-Observer Solo Fallback Bar Chart
const fallbackOption = computed(() => {
  const sub = report.value?.subset_metrics ?? {}
  const keys = Object.keys(sub)
  if (keys.length === 0) return null
  const isReg = 'observer_rmse' in (sub[keys[0]] ?? {})
  const labels = keys.map((k) => (k === 'all_observers' ? 'All Observers' : k.replace(/^only_/, 'Solo: ')))
  if (isReg) {
    return {
      tooltip: { trigger: 'axis' },
      legend: { bottom: 0 },
      toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
      grid: { left: 58, right: 20, top: 20, bottom: 56 },
      xAxis: { type: 'category', data: labels, axisLabel: { rotate: 16 } },
      yAxis: { type: 'value', name: 'Held-Out RMSE (lower is better)' },
      series: [
        { name: 'Observer Lab (Zero Retrain)', type: 'bar', itemStyle: { color: '#2563eb' }, data: keys.map((k) => sub[k].observer_rmse) },
        { name: 'Naive Mean-Imputed Baseline', type: 'bar', itemStyle: { color: '#94a3b8' }, data: keys.map((k) => sub[k].naive_impute_rmse) },
      ],
    }
  }
  return {
    tooltip: { trigger: 'axis' },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 58, right: 20, top: 20, bottom: 56 },
    xAxis: { type: 'category', data: labels, axisLabel: { rotate: 16 } },
    yAxis: { type: 'value', max: 1, name: 'Accuracy' },
    series: [{ name: 'Observer Accuracy', type: 'bar', itemStyle: { color: '#10b981' }, data: keys.map((k) => sub[k].observer_accuracy) }],
  }
})

// 3. Cross-Observer Translation R^2 Heatmap
const translationHeatmapOption = computed(() => {
  const tm = report.value?.translation_matrix ?? {}
  const targets = Object.keys(tm)
  if (targets.length === 0) return null
  const sources = ['all_other_observers', ...targets]
  const data: [number, number, number | string][] = []
  targets.forEach((dst, y) => {
    sources.forEach((src, x) => {
      const val = tm[dst]?.[src]?.r2
      data.push([x, y, val !== undefined ? Number(val.toFixed(3)) : '-'])
    })
  })
  return {
    tooltip: { position: 'top' },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 115, right: 48, top: 20, bottom: 60 },
    xAxis: { type: 'category', data: sources.map((s) => (s === 'all_other_observers' ? 'All Others' : s)), axisLabel: { rotate: 20 } },
    yAxis: { type: 'category', data: targets, name: 'Target Observer' },
    visualMap: { min: 0, max: 1, right: 0, top: 'center', inRange: { color: ['#fee2e2', '#fef08a', '#22c55e'] } },
    series: [{ name: 'Translation R²', type: 'heatmap', data, label: { show: true } }],
  }
})

// 4. Latent Space 2D Explorer
const latentOption = computed(() => {
  const lp = report.value?.latent_preview
  if (!lp || !lp.s0 || lp.s0.length === 0) return null
  const pts = lp.s0.map((x, i) => [x, lp.s1[i] ?? 0, lp.regime_ood[i] ?? 0])
  return {
    tooltip: { trigger: 'item', formatter: (p: any) => `s₀=${p.data[0]}<br/>s₁=${p.data[1]}<br/>Regime OOD=${p.data[2]}` },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 52, right: 54, top: 20, bottom: 40 },
    xAxis: { type: 'value', name: 'Shared Factor s₀', scale: true },
    yAxis: { type: 'value', name: 'Shared Factor s₁', scale: true },
    visualMap: { dimension: 2, min: 0, max: 3.5, right: 0, top: 'center', text: ['Extreme', 'Typical'], inRange: { color: ['#2563eb', '#14b8a6', '#f59e0b', '#ef4444'] } },
    series: [{ name: 'Samples', type: 'scatter', symbolSize: 7, data: pts }],
  }
})

// 5. Hollow-Shell Radial Histogram
const radialHistOption = computed(() => {
  const g = report.value?.geometry_summary
  if (!g || !g.available || !g.radial_hist) return null
  const edges = g.radial_hist.edges
  const labels = g.radial_hist.counts.map((_, i) => `${edges[i]?.toFixed(2)}–${edges[i + 1]?.toFixed(2)}`)
  return {
    tooltip: { trigger: 'axis' },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 48, right: 20, top: 20, bottom: 52 },
    xAxis: { type: 'category', data: labels, axisLabel: { rotate: 35, fontSize: 10 }, name: 'Normalized Radius r / median(r)' },
    yAxis: { type: 'value', name: 'Count' },
    series: [
      {
        name: 'Radius Distribution',
        type: 'bar',
        itemStyle: { color: g.is_hollow_shell ? '#8b5cf6' : '#64748b' },
        data: g.radial_hist.counts,
      },
    ],
  }
})

// 6. Causal DAG Graph (`structure` mode)
const causalGraphOption = computed(() => {
  const st = report.value?.structure_summary
  if (!st || st.nodes.length === 0) return null
  const n = st.nodes.length
  const nodes = st.nodes.map((nm, i) => ({
    name: nm,
    x: 120 + 220 * Math.cos((2 * Math.PI * i) / Math.max(n, 1) - Math.PI / 2),
    y: 140 + 90 * Math.sin((2 * Math.PI * i) / Math.max(n, 1) - Math.PI / 2),
    symbolSize: 54,
    itemStyle: { color: '#2563eb' },
  }))
  const links = (st.edges_detailed.length > 0 ? st.edges_detailed : st.directed_edges.map((e) => ({
    source: e.src_name,
    target: e.dst_name,
    directed: true,
    partial_corr: e.partial_corr,
    structural_weight: null,
  }))).map((e) => ({
    source: e.source,
    target: e.target,
    symbol: e.directed ? ['none', 'arrow'] : ['none', 'none'],
    symbolSize: [6, 14],
    lineStyle: { width: 2.5, curveness: 0.12, color: e.directed ? '#0ea5e9' : '#94a3b8' },
    label: { show: true, formatter: e.structural_weight !== null ? `w=${e.structural_weight}` : `r=${e.partial_corr}` },
  }))
  return {
    tooltip: {},
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    series: [{ type: 'graph', layout: 'none', roam: true, label: { show: true, color: '#fff', fontSize: 11 }, data: nodes, links }],
  }
})

// 7. Dynamics Trajectory + Forecast Fan (`dynamics` mode)
const dynamicsForecastOption = computed(() => {
  const d = report.value?.dynamics_summary
  if (!d || d.smooth_latent.length === 0) return null
  const obsT = d.observed_time
  const fcT = d.forecast_time
  const smooth0 = d.smooth_latent.map((row, i) => [obsT[i] ?? i, Number((row[0] ?? 0).toFixed(4))])
  const fcMean0 = d.forecast_latent_mean.map((row, i) => [fcT[i] ?? (obsT.length + i), Number((row[0] ?? 0).toFixed(4))])
  const fcHi0 = d.forecast_latent_mean.map((row, i) => [fcT[i] ?? (obsT.length + i), Number(((row[0] ?? 0) + 1.96 * (d.forecast_latent_std[i]?.[0] ?? 0)).toFixed(4))])
  const fcLo0 = d.forecast_latent_mean.map((row, i) => [fcT[i] ?? (obsT.length + i), Number(((row[0] ?? 0) - 1.96 * (d.forecast_latent_std[i]?.[0] ?? 0)).toFixed(4))])
  return {
    tooltip: { trigger: 'axis' },
    legend: { bottom: 0 },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 52, right: 20, top: 20, bottom: 42 },
    xAxis: { type: 'value', name: 'Time', scale: true },
    yAxis: { type: 'value', name: 'Shared Factor s₀', scale: true },
    series: [
      { name: 'RTS Smoothed History', type: 'line', showSymbol: false, lineStyle: { color: '#2563eb', width: 2 }, data: smooth0 },
      { name: 'Forecast Mean', type: 'line', showSymbol: false, lineStyle: { color: '#10b981', width: 2.5 }, data: fcMean0 },
      { name: 'Forecast +95%', type: 'line', showSymbol: false, lineStyle: { type: 'dashed', color: '#10b981', opacity: 0.6 }, data: fcHi0 },
      { name: 'Forecast -95%', type: 'line', showSymbol: false, lineStyle: { type: 'dashed', color: '#10b981', opacity: 0.6 }, data: fcLo0 },
    ],
  }
})

// Baseline table data
const baselineRows = computed(() =>
  Object.entries(report.value?.baseline_comparison ?? {}).map(([method, metrics]) => ({ method, ...metrics })),
)
const baselineCols = computed(() => {
  if (baselineRows.value.length === 0) return []
  return Object.keys(baselineRows.value[0]).map((k) => ({ title: k, key: k }))
})

const cvRows = computed(() => report.value?.cv_summary?.folds ?? [])
const cvCols = computed(() => (cvRows.value.length > 0 ? Object.keys(cvRows.value[0]).map((k) => ({ title: k, key: k })) : []))
</script>

<template>
  <NEmpty v-if="!report" description="Run Calibration & Validity Audit in Step 1 first." />
  <NSpace v-else vertical :size="16">
    <!-- SUPERVISED BENCHMARKS & SCATTER -->
    <NGrid v-if="baselineRows.length > 0" :cols="2" :x-gap="14" :y-gap="14" responsive="screen" item-responsive>
      <NGi span="2 m:1">
        <FoldableSection title="Held-Out Predictions vs. Actual (2-Axis OOD)">
          <EChartBox v-if="predScatterOption" :option="predScatterOption" :dark="darkMode" height="290px" />
          <NText v-else depth="3">Classification Accuracy: {{ ((report.eval_preview?.accuracy ?? 0) * 100).toFixed(1) }}%</NText>
        </FoldableSection>
      </NGi>
      <NGi span="2 m:1">
        <FoldableSection title="Zero-Retraining Missing-Observer Fallback">
          <EChartBox v-if="fallbackOption" :option="fallbackOption" :dark="darkMode" height="290px" />
        </FoldableSection>
      </NGi>
    </NGrid>

    <FoldableSection v-if="baselineRows.length > 0" title="Apples-to-Apples Held-Out Benchmarks">
      <div style="overflow-x: auto">
        <NDataTable :columns="baselineCols" :data="baselineRows" size="small" :pagination="false" />
      </div>
    </FoldableSection>

    <!-- CROSS-VALIDATION SUMMARY -->
    <FoldableSection v-if="report.cv_summary" :title="`Cross-Validation (${report.cv_summary.strategy} · ${report.cv_summary.n_folds} Folds)`">
      <NSpace vertical :size="12">
        <NFlex :size="20" :wrap="true">
          <NStatistic
            v-for="(agg, mk) in report.cv_summary.aggregate"
            :key="mk"
            :label="String(mk).toUpperCase()"
            :value="`${agg.mean.toFixed(4)} ± ${agg.std.toFixed(4)}`"
          />
        </NFlex>
        <div style="overflow-x: auto">
          <NDataTable :columns="cvCols" :data="cvRows" size="small" :pagination="false" />
        </div>
      </NSpace>
    </FoldableSection>

    <!-- CROSS-OBSERVER TRANSLATION MATRIX -->
    <FoldableSection v-if="translationHeatmapOption" title="Cross-Observer Translation Matrix (Held-Out R²)">
      <EChartBox :option="translationHeatmapOption" :dark="darkMode" height="290px" />
    </FoldableSection>

    <!-- DYNAMICS FORECAST FAN -->
    <FoldableSection v-if="dynamicsForecastOption && report.dynamics_summary" title="State-Space Kalman/RTS Smoothing & Forecast Fan">
      <NSpace vertical :size="10">
        <NFlex :size="12" align="center" :wrap="true">
          <NTag type="info">Mode: {{ report.dynamics_summary.mode_used }}</NTag>
          <NTag type="success">Spectral Radius: {{ report.dynamics_summary.spectral_radius }}</NTag>
          <NTag v-if="report.dynamics_summary.equations.length" :bordered="false">
            ODE: {{ report.dynamics_summary.equations.join(' | ') }}
          </NTag>
        </NFlex>
        <EChartBox :option="dynamicsForecastOption" :dark="darkMode" height="310px" />
      </NSpace>
    </FoldableSection>

    <!-- CAUSAL DAG & INTERACTIVE do() SIMULATOR -->
    <FoldableSection v-if="causalGraphOption && report.structure_summary" title="Discovered Causal Graph & Pearl do() Simulator">
      <NGrid :cols="2" :x-gap="14" :y-gap="14" responsive="screen" item-responsive>
        <NGi span="2 m:1">
          <EChartBox :option="causalGraphOption" :dark="darkMode" height="300px" />
        </NGi>
        <NGi span="2 m:1">
          <NSpace vertical :size="12">
            <NText strong>Compare Causal Intervention do(X = v) vs. Observational E[· | X = v]</NText>
            <NFlex :size="10" align="center">
              <NSelect
                v-model:value="doNode"
                size="small"
                style="width: 170px"
                :options="report.structure_summary.nodes.map((n) => ({ label: n, value: n }))"
              />
              <NText>set to {{ doValue.toFixed(1) }} σ</NText>
            </NFlex>
            <NSlider v-model:value="doValue" :min="-3" :max="3" :step="0.5" />
            <NButton type="primary" size="small" :loading="busy" @click="runDoIntervention({ [doNode]: doValue })">
              Simulate do({{ doNode }} = {{ doValue.toFixed(1) }})
            </NButton>
            <NAlert v-if="interventionResult" type="info" :show-icon="false">
              <div v-for="v in interventionResult.do.variables" :key="v.name" style="font-size: 13px">
                <strong>{{ v.name }}</strong>: do() = <code>{{ v.mean }}</code> (±{{ v.std }}) ·
                observational = <code>{{ interventionResult.conditional.variables.find((x: any) => x.name === v.name)?.mean }}</code>
              </div>
            </NAlert>
          </NSpace>
        </NGi>
      </NGrid>
    </FoldableSection>

    <!-- LATENT EXPLORER & HOLLOW-SHELL HELIX DIAGNOSTIC -->
    <NGrid :cols="2" :x-gap="14" :y-gap="14" responsive="screen" item-responsive>
      <NGi span="2 m:1">
        <FoldableSection title="Shared Latent Space Explorer (s₀ vs. s₁)">
          <EChartBox v-if="latentOption" :option="latentOption" :dark="darkMode" height="290px" />
        </FoldableSection>
      </NGi>
      <NGi span="2 m:1">
        <FoldableSection title="Helix / Hollow-Shell Test (κ_rad < 2)">
          <NSpace v-if="report.geometry_summary?.available" vertical :size="8">
            <NAlert :type="report.geometry_summary.is_hollow_shell ? 'success' : 'info'" :show-icon="false">
              {{ report.geometry_summary.verdict }}
            </NAlert>
            <NFlex :size="12" :wrap="true">
              <NTag size="small">κ_rad = {{ report.geometry_summary.kappa_rad }}</NTag>
              <NTag size="small">Phase Coherence = {{ report.geometry_summary.phase_coherence }}</NTag>
              <NTag v-if="report.geometry_summary.screw_crystallization_drop !== null" size="small" type="info">
                Screw Crystallization Drop = {{ (Number(report.geometry_summary.screw_crystallization_drop) * 100).toFixed(1) }}%
              </NTag>
            </NFlex>
            <EChartBox v-if="radialHistOption" :option="radialHistOption" :dark="darkMode" height="210px" />
          </NSpace>
          <NText v-else depth="3">{{ report.geometry_summary?.reason ?? 'Geometry test unavailable.' }}</NText>
        </FoldableSection>
      </NGi>
    </NGrid>

    <NFlex justify="space-between">
      <NButton @click="activeStep = 2">← Back to Calibration &amp; Validity</NButton>
      <NButton type="primary" @click="activeStep = 4">Next: Run on New Data &amp; Fault Sandbox →</NButton>
    </NFlex>
  </NSpace>
</template>
