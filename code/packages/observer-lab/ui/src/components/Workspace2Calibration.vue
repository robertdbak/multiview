<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  NAlert,
  NButton,
  NCard,
  NEmpty,
  NFlex,
  NGi,
  NGrid,
  NSelect,
  NSpace,
  NStatistic,
  NTag,
  NText,
} from 'naive-ui'
import EChartBox from '@/components/EChartBox.vue'
import FoldableSection from '@/components/FoldableSection.vue'
import { useLabStore } from '@/composables/useLabStore'

const { report, darkMode, activeStep } = useLabStore()

const selectedObsForChannels = ref<string>('')
const selectedObsForPsi = ref<string>('')

watch(
  () => report.value,
  (rep) => {
    if (!rep) return
    const names = Object.keys(rep.observer_snr)
    if (names.length > 0 && !names.includes(selectedObsForChannels.value)) {
      selectedObsForChannels.value = names[0]
    }
    const psiNames = Object.keys(rep.dense_psi_corr).filter((k) => Boolean(rep.dense_psi_corr[k]?.corr_matrix))
    selectedObsForPsi.value = psiNames[0] ?? ''
  },
  { immediate: true },
)

const snrObserverOptions = computed(() =>
  Object.keys(report.value?.observer_snr ?? {}).map((k) => ({ label: k, value: k })),
)

const psiObserverOptions = computed(() =>
  Object.keys(report.value?.dense_psi_corr ?? {})
    .filter((k) => Boolean(report.value?.dense_psi_corr[k]?.corr_matrix))
    .map((k) => ({ label: `${k} (max off-diag r=${report.value?.dense_psi_corr[k].max_offdiag_psi_corr})`, value: k })),
)

// Chart 1: Shared Signal vs Private Noise stacked bar
const commonPrivateOption = computed(() => {
  const snr = report.value?.observer_snr ?? {}
  const names = Object.keys(snr)
  return {
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    legend: { bottom: 0 },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 130, right: 24, top: 24, bottom: 38 },
    xAxis: { type: 'value', max: 100, axisLabel: { formatter: '{value}%' } },
    yAxis: { type: 'category', data: names },
    series: [
      {
        name: 'Shared Signal (P_m)',
        type: 'bar',
        stack: 'total',
        itemStyle: { color: '#2563eb' },
        data: names.map((n) => Number((snr[n].common_share * 100).toFixed(1))),
      },
      {
        name: 'Private Noise (Ψ_m)',
        type: 'bar',
        stack: 'total',
        itemStyle: { color: '#f97316' },
        data: names.map((n) => Number((snr[n].private_share * 100).toFixed(1))),
      },
    ],
  }
})

// Chart 2: Per-channel SNR bar chart
const channelSnrOption = computed(() => {
  const info = report.value?.observer_snr?.[selectedObsForChannels.value]
  const chs = (info?.channels ?? []).slice(0, 16)
  return {
    tooltip: { trigger: 'axis' },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 120, right: 24, top: 20, bottom: 28 },
    xAxis: { type: 'value', name: 'SNR (P / Ψ)' },
    yAxis: { type: 'category', data: chs.map((c) => c.name).reverse() },
    series: [
      {
        name: 'Channel SNR',
        type: 'bar',
        itemStyle: { color: '#0ea5e9', borderRadius: [0, 4, 4, 0] },
        data: chs.map((c) => c.snr).reverse(),
      },
    ],
  }
})

// Chart 3: Cross-Observer Residual Coupling Heatmap (V06)
const couplingHeatmapOption = computed(() => {
  const mat = report.value?.coupled_matrix ?? {}
  const names = Object.keys(mat)
  const data: [number, number, number][] = []
  names.forEach((rowNm, y) => {
    names.forEach((colNm, x) => {
      data.push([x, y, Number((mat[rowNm]?.[colNm] ?? 0).toFixed(3))])
    })
  })
  return {
    tooltip: { position: 'top' },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 110, right: 45, top: 18, bottom: 58 },
    xAxis: { type: 'category', data: names, axisLabel: { rotate: 20 } },
    yAxis: { type: 'category', data: names },
    visualMap: { min: 0, max: 1, calculable: false, orient: 'vertical', right: 0, top: 'center', inRange: { color: ['#dcfce7', '#fde047', '#ef4444'] } },
    series: [{ name: 'Residual Coupling', type: 'heatmap', data, label: { show: names.length <= 8 } }],
  }
})

// Chart 4: Intra-Observer Dense Psi_m correlation heatmap OR Solo Glasses error reduction
const soloGlassesOption = computed(() => {
  const gg = report.value?.solo_glasses_gain ?? {}
  const names = Object.keys(gg)
  return {
    tooltip: { trigger: 'axis' },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 120, right: 24, top: 20, bottom: 32 },
    xAxis: { type: 'value', max: 100, axisLabel: { formatter: '{value}%' } },
    yAxis: { type: 'category', data: names },
    series: [
      {
        name: 'Solo Glasses Error Cut',
        type: 'bar',
        itemStyle: { color: '#10b981', borderRadius: [0, 4, 4, 0] },
        data: names.map((n) => gg[n].solo_error_reduction_pct),
      },
    ],
  }
})

const densePsiOption = computed(() => {
  const entry = report.value?.dense_psi_corr?.[selectedObsForPsi.value]
  const mat = entry?.corr_matrix ?? []
  const labels = (report.value?.recipe.channel_names?.[selectedObsForPsi.value] ?? []).slice(0, mat.length)
  const axes = labels.length === mat.length ? labels : mat.map((_, i) => `ch${i}`)
  const data: [number, number, number][] = []
  mat.forEach((row, y) => row.forEach((val, x) => data.push([x, y, Number(val.toFixed(2))])))
  return {
    tooltip: { position: 'top' },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 85, right: 45, top: 16, bottom: 50 },
    xAxis: { type: 'category', data: axes, axisLabel: { rotate: 28, fontSize: 10 } },
    yAxis: { type: 'category', data: axes, axisLabel: { fontSize: 10 } },
    visualMap: { min: -1, max: 1, right: 0, top: 'center', inRange: { color: ['#2563eb', '#f8fafc', '#dc2626'] } },
    series: [{ name: 'Dense Ψ_m Corr', type: 'heatmap', data, label: { show: axes.length <= 8 } }],
  }
})

function badgeType(st: string): 'success' | 'info' | 'warning' | 'error' | 'default' {
  if (st === 'pass') return 'success'
  if (st === 'auto_fixed') return 'info'
  if (st === 'warn') return 'warning'
  if (st === 'fail') return 'error'
  return 'default'
}
</script>

<template>
  <NEmpty v-if="!report" description="Load data in Step 1 and run Calibration & Validity Audit." />
  <NSpace v-else vertical :size="16">
    <NAlert
      v-if="report.overall_status === 'blocked'"
      type="warning"
      title="Calibration paused by Check V00"
    >
      Active observers appear pre-normalized or reduced. Supply raw measurements in Step 1 or switch Check V00 to Warn.
    </NAlert>
    <NAlert
      v-else-if="report.recipe.dropped_observers && report.recipe.dropped_observers.length > 0"
      type="info"
      title="Skipped duplicate pre-processed slots (Check V00)"
    >
      Skipped <strong>{{ report.recipe.dropped_observers.join(', ') }}</strong> and calibrated on raw observers: <strong>{{ report.recipe.observer_order.join(', ') }}</strong>.
    </NAlert>

    <!-- HEADLINE KPI ROW -->
    <NCard size="small">
      <NGrid :cols="5" :x-gap="14" :y-gap="10" responsive="screen" item-responsive>
        <NGi span="5 s:2 m:1">
          <NStatistic label="Independent Observers (M_eff)" :value="report.recipe.m_eff">
            <template #suffix>
              <NTag size="tiny" :type="report.recipe.identifiable ? 'success' : 'warning'">
                {{ report.recipe.identifiable ? 'Separable ≥ 3' : '< 3' }}
              </NTag>
            </template>
          </NStatistic>
        </NGi>
        <NGi span="5 s:2 m:1">
          <NStatistic label="Shared Factors (K)" :value="report.recipe.k_shared" />
        </NGi>
        <NGi span="5 s:2 m:1">
          <NStatistic label="Mean Shared Signal" :value="`${(Number(report.headlines.mean_common_share ?? 0) * 100).toFixed(1)}%`" />
        </NGi>
        <NGi span="5 s:2 m:1">
          <NStatistic label="Engine / Readout" :value="`${report.engine_used}`" />
        </NGi>
        <NGi span="5 s:2 m:1">
          <NStatistic label="Validity Checks" :value="`${report.headlines.checks_passed} / ${report.checks.length}`" />
        </NGi>
      </NGrid>
    </NCard>

    <!-- CHARTS ROW 1: SHARED VS PRIVATE & CHANNEL SNR -->
    <NGrid :cols="2" :x-gap="14" :y-gap="14" responsive="screen" item-responsive>
      <NGi span="2 m:1">
        <FoldableSection title="Common Signal vs. Private Noise (P_m vs Ψ_m)">
          <EChartBox :option="commonPrivateOption" :dark="darkMode" height="270px" />
        </FoldableSection>
      </NGi>
      <NGi span="2 m:1">
        <FoldableSection title="Per-Channel Signal-to-Noise Ratio (SNR)">
          <template #header-extra>
            <NSelect v-model:value="selectedObsForChannels" :options="snrObserverOptions" size="tiny" style="width: 160px" />
          </template>
          <EChartBox :option="channelSnrOption" :dark="darkMode" height="270px" />
        </FoldableSection>
      </NGi>
    </NGrid>

    <!-- CHARTS ROW 2: RESIDUAL COUPLING & SOLO GLASSES / DENSE PSI -->
    <NGrid :cols="2" :x-gap="14" :y-gap="14" responsive="screen" item-responsive>
      <NGi span="2 m:1">
        <FoldableSection title="Cross-Observer Residual Coupling (V06 Clone Check)">
          <EChartBox :option="couplingHeatmapOption" :dark="darkMode" height="275px" />
        </FoldableSection>
      </NGi>
      <NGi span="2 m:1">
        <FoldableSection v-if="psiObserverOptions.length > 0" title="Intra-Observer Dense Ψ_m Noise Correlation">
          <template #header-extra>
            <NSelect v-model:value="selectedObsForPsi" :options="psiObserverOptions" size="tiny" style="width: 200px" />
          </template>
          <EChartBox :option="densePsiOption" :dark="darkMode" height="275px" />
        </FoldableSection>
        <FoldableSection v-else title="Solo Glasses Error Reduction (Working Alone)">
          <EChartBox :option="soloGlassesOption" :dark="darkMode" height="275px" />
        </FoldableSection>
      </NGi>
    </NGrid>

    <!-- SOLO GLASSES & COROLLARY 2 FALSIFICATION -->
    <NGrid v-if="psiObserverOptions.length > 0 || Object.keys(report.overid_spread).length > 0" :cols="2" :x-gap="14" :y-gap="14" responsive="screen" item-responsive>
      <NGi v-if="psiObserverOptions.length > 0" span="2 m:1">
        <FoldableSection title="Solo Glasses Noise Reduction (Working Alone)">
          <EChartBox :option="soloGlassesOption" :dark="darkMode" height="230px" />
        </FoldableSection>
      </NGi>
      <NGi v-if="Object.keys(report.overid_spread).length > 0" span="2 m:1">
        <FoldableSection title="Corollary 2 Over-Identification Spread (M ≥ 4)">
          <NSpace vertical :size="8">
            <NText depth="3" style="font-size: 12px">
              With ≥ 4 observers, independent triples estimate each observer's shared covariance P_m. Values near 0 confirm orthogonal private errors from the data alone.
            </NText>
            <NFlex v-for="(val, nm) in report.overid_spread" :key="nm" justify="space-between" align="center">
              <NText strong>{{ nm }}</NText>
              <NTag :type="val < 0.25 ? 'success' : val < 0.35 ? 'warning' : 'error'" size="small">
                spread = {{ val.toFixed(4) }}
              </NTag>
            </NFlex>
          </NSpace>
        </FoldableSection>
      </NGi>
    </NGrid>

    <!-- ALL 14 VALIDITY CHECKS (V00–V13) -->
    <FoldableSection
      title="Scientific Validity Audit (V00–V13)"
      :badge="`${report.headlines.checks_passed}/${report.checks.length} passed`"
      :badge-type="report.overall_status === 'blocked' ? 'error' : 'success'"
    >
      <NSpace vertical :size="8">
        <NAlert
          v-for="chk in report.checks"
          :key="chk.check_id"
          :type="badgeType(chk.status)"
          :show-icon="false"
        >
          <NFlex justify="space-between" align="center">
            <NText strong>{{ chk.check_id }} · {{ chk.title }}</NText>
            <NTag :type="badgeType(chk.status)" size="tiny">{{ chk.status.toUpperCase() }}</NTag>
          </NFlex>
          <div style="font-size: 13px; margin-top: 2px">{{ chk.summary }}</div>
          <div v-if="chk.recommendation" style="font-size: 12px; margin-top: 4px; opacity: 0.88">
            <strong>Recommendation:</strong> {{ chk.recommendation }}
          </div>
        </NAlert>
      </NSpace>
    </FoldableSection>

    <NFlex justify="space-between">
      <NButton @click="activeStep = 1">← Back to Data &amp; Observers</NButton>
      <NButton type="primary" @click="activeStep = 3">Next: Analysis &amp; Visual Explorer →</NButton>
    </NFlex>
  </NSpace>
</template>
