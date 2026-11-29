<script setup lang="ts">
import { CloudUploadOutline } from '@vicons/ionicons5'
import { computed, ref, watch } from 'vue'
import {
  NAlert,
  NButton,
  NCard,
  NCheckbox,
  NCheckboxGroup,
  NDataTable,
  NEmpty,
  NFlex,
  NGi,
  NGrid,
  NIcon,
  NSelect,
  NSlider,
  NSpace,
  NStatistic,
  NSwitch,
  NTabPane,
  NTabs,
  NTag,
  NText,
} from 'naive-ui'
import { getHoldoutCsvUrl } from '@/api/client'
import EChartBox from '@/components/EChartBox.vue'
import FoldableSection from '@/components/FoldableSection.vue'
import { useLabStore } from '@/composables/useLabStore'

const {
  session,
  report,
  darkMode,
  busy,
  activeStep,
  scoreResult,
  faultControls,
  faultResult,
  runScoreNew,
  runScoreHoldout,
  runFaultSimulation,
} = useLabStore()

const newFiles = ref<File[]>([])
const operation = ref<'predict' | 'translate' | 'denoise'>('predict')
const targetObserver = ref<string | null>(null)
const selectedActiveObservers = ref<string[]>([])
const soloGlassesMode = ref<boolean>(true)

const observerOptions = computed(() =>
  (report.value?.recipe.observer_order ?? []).map((o) => ({ label: o, value: o })),
)

const holdoutAvailable = computed(() => Boolean(session.value?.extra_meta?.holdout_available))
const holdoutNRows = computed(() => session.value?.extra_meta?.holdout_n_rows ?? 0)
const holdoutDesc = computed(() => session.value?.extra_meta?.holdout_description ?? '')
const holdoutCsvUrl = computed(() => (session.value ? getHoldoutCsvUrl(session.value.session_id) : '#'))

watch(
  () => report.value,
  (rep) => {
    if (!rep) return
    operation.value = rep.mode === 'translate' ? 'translate' : 'predict'
    const order = rep.recipe.observer_order
    targetObserver.value = order.length >= 4 ? order[order.length - 2] : (order[order.length - 1] ?? null)
    selectedActiveObservers.value = []
  },
  { immediate: true },
)

function onNewFileChange(ev: Event): void {
  const input = ev.target as HTMLInputElement
  if (input.files && input.files.length > 0) {
    newFiles.value = Array.from(input.files)
  }
}

async function handleRunNewData(): Promise<void> {
  if (newFiles.value.length === 0) return
  await runScoreNew({
    files: newFiles.value,
    operation: operation.value,
    targetObserver: operation.value === 'translate' ? (targetObserver.value || report.value?.recipe.observer_order[0]) : null,
    activeObservers: selectedActiveObservers.value.length > 0 ? selectedActiveObservers.value : undefined,
    soloGlasses: soloGlassesMode.value,
  })
}

async function handleRunHoldout(overrideActive?: string[]): Promise<void> {
  const act = overrideActive ?? (selectedActiveObservers.value.length > 0 ? selectedActiveObservers.value : undefined)
  await runScoreHoldout({
    operation: operation.value,
    targetObserver: operation.value === 'translate' ? (targetObserver.value || report.value?.recipe.observer_order[0]) : null,
    activeObservers: act,
    soloGlasses: soloGlassesMode.value,
  })
}

const scoreCols = computed(() => {
  const rows = scoreResult.value?.preview_rows ?? []
  return rows.length > 0 ? Object.keys(rows[0]).map((k) => ({ title: k, key: k })) : []
})

// Held-Out Predicted vs. Actual Scatter (colored by 2-Axis OOD Alerts)
const holdoutScatterOption = computed(() => {
  const sc = scoreResult.value?.eval_scatter
  if (!sc || sc.actual.length === 0) return null
  const normal: [number, number, string][] = []
  const extreme: [number, number, string][] = []
  const glitch: [number, number, string][] = []
  let lo = Infinity
  let hi = -Infinity
  for (let i = 0; i < sc.actual.length; i++) {
    const a = sc.actual[i]
    const p = sc.predicted[i]
    const sid = sc.sample_id[i] ?? String(i + 1)
    lo = Math.min(lo, a, p)
    hi = Math.max(hi, a, p)
    if (sc.conflict_flag[i]) glitch.push([a, p, sid])
    else if (sc.regime_flag[i]) extreme.push([a, p, sid])
    else normal.push([a, p, sid])
  }
  return {
    tooltip: {
      trigger: 'item',
      formatter: (p: any) =>
        Array.isArray(p.value)
          ? `<b>${p.value[2] ?? ''}</b><br/>Actual: ${p.value[0]}<br/>Predicted: ${p.value[1]}`
          : '',
    },
    legend: { bottom: 0 },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 56, right: 20, top: 22, bottom: 44 },
    xAxis: { type: 'value', name: `Held-Out Actual (${sc.label})`, nameLocation: 'middle', nameGap: 24, scale: true },
    yAxis: { type: 'value', name: 'Predicted', scale: true },
    series: [
      { name: 'Normal Held-Out', type: 'scatter', symbolSize: 7, itemStyle: { color: '#2563eb', opacity: 0.78 }, data: normal },
      { name: 'Extreme Shared State (Regime OOD)', type: 'scatter', symbolSize: 9, itemStyle: { color: '#f59e0b' }, data: extreme },
      { name: 'Observer Disagreement (Glitch OOD)', type: 'scatter', symbolSize: 9, symbol: 'diamond', itemStyle: { color: '#ef4444' }, data: glitch },
      {
        name: 'Identity (y = x)',
        type: 'line',
        showSymbol: false,
        lineStyle: { color: '#94a3b8', type: 'dashed', width: 1.4 },
        data: [
          [lo, lo],
          [hi, hi],
        ],
      },
    ],
  }
})

// Fault Sandbox 2-Axis OOD Plot
const faultOodOption = computed(() => {
  const rows = (faultResult.value?.series ?? []) as Record<string, any>[]
  if (rows.length === 0) return null
  const xs = rows.map((r) => r.row)
  return {
    tooltip: { trigger: 'axis' },
    legend: { bottom: 0 },
    toolbox: { feature: { saveAsImage: { title: 'Save PNG' } } },
    grid: { left: 52, right: 20, top: 20, bottom: 42 },
    xAxis: { type: 'category', data: xs, name: 'Sample Row' },
    yAxis: { type: 'value', name: 'OOD Score (σ)' },
    series: [
      { name: 'Extreme Shared State (Regime OOD)', type: 'line', showSymbol: false, itemStyle: { color: '#f59e0b' }, data: rows.map((r) => r.regime_ood) },
      { name: 'Observer Disagreement (Glitch OOD)', type: 'line', showSymbol: false, itemStyle: { color: '#ef4444' }, data: rows.map((r) => r.conflict_ood) },
    ],
  }
})

function quickFault(kind: 'clean' | 'dropout' | 'glitch' | 'extreme'): void {
  const all = [...(report.value?.recipe.observer_order ?? [])]
  if (kind === 'clean') {
    faultControls.activeObservers = all
    faultControls.glitchSigma = 0
    faultControls.regimeShiftSigma = 0
  } else if (kind === 'dropout') {
    faultControls.activeObservers = all.length > 1 ? all.slice(1) : all
    faultControls.glitchSigma = 0
    faultControls.regimeShiftSigma = 0
  } else if (kind === 'glitch') {
    faultControls.activeObservers = all
    faultControls.glitchObserver = all[0] ?? null
    faultControls.glitchSigma = 10
    faultControls.regimeShiftSigma = 0
  } else {
    faultControls.activeObservers = all
    faultControls.glitchSigma = 0
    faultControls.regimeShiftSigma = 4.5
  }
  void runFaultSimulation()
}
</script>

<template>
  <NEmpty v-if="!report" description="Calibrate your Observers in Step 1 before scoring new data." />
  <NSpace v-else vertical :size="16">
    <NTabs type="line" animated>
      <!-- TAB 1: REAL SCIENTIST DEPLOYMENT ON HELD-OUT OR BRAND-NEW UNLABELED DATA -->
      <NTabPane name="deploy" tab="Run on Held-Out / New Data (Predict · Translate · Denoise)">
        <NCard size="small">
          <NSpace vertical :size="14">
            <NAlert v-if="holdoutAvailable" type="success" title="Built-In Unseen Held-Out Cohort Ready (Zero Leakage)">
              <NSpace vertical :size="8">
                <NText>{{ holdoutDesc }}</NText>
                <NFlex align="center" :size="8" :wrap="true">
                  <NButton type="primary" size="small" :loading="busy" @click="handleRunHoldout()">
                    Score Built-In Held-Out Cohort ({{ holdoutNRows }} samples)
                  </NButton>
                  <NButton
                    v-if="operation === 'predict' && report.recipe.observer_order.length > 1"
                    size="small"
                    secondary
                    type="info"
                    :loading="busy"
                    @click="handleRunHoldout([report.recipe.observer_order[0]])"
                  >
                    Try Solo-Observer Fallback ({{ report.recipe.observer_order[0] }} Only)
                  </NButton>
                  <NButton tag="a" :href="holdoutCsvUrl" size="small" secondary>
                    Download Held-Out Cohort (.csv)
                  </NButton>
                </NFlex>
              </NSpace>
            </NAlert>
            <NAlert v-else type="info" :show-icon="false">
              Upload new lab samples (<code>.csv</code>, <code>.parquet</code>, <code>.h5ad</code>, <code>.npz</code>) — even if only
              <strong>one</strong> calibrated Observer was measured! Observer Lab outputs predictions with calibrated 95% intervals, cross-observer translations, or Solo-Glasses denoised data plus 2-axis OOD alerts.
            </NAlert>

            <NGrid :cols="3" :x-gap="12" :y-gap="12" responsive="screen" item-responsive>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Operation</NText>
                <NSelect
                  v-model:value="operation"
                  size="small"
                  :options="[
                    { label: 'Predict Target + 95% CI + Latents (.csv)', value: 'predict' },
                    { label: 'Translate into Another Observer (.csv)', value: 'translate' },
                    { label: 'Denoise Observer Readings (.npz)', value: 'denoise' },
                  ]"
                />
              </NGi>
              <NGi v-if="operation === 'translate'" span="3 m:1">
                <NText depth="3" style="font-size: 12px">Target Observer to Predict</NText>
                <NSelect v-model:value="targetObserver" size="small" :options="observerOptions" placeholder="Choose target observer" />
              </NGi>
              <NGi v-if="operation === 'denoise'" span="3 m:1">
                <NText depth="3" style="font-size: 12px">Denoising Mode</NText>
                <div style="margin-top: 4px">
                  <NSwitch v-model:value="soloGlassesMode">
                    <template #checked>Solo Glasses (independent per observer)</template>
                    <template #unchecked>Full Multi-Observer Consensus</template>
                  </NSwitch>
                </div>
              </NGi>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Restrict Active Observers (Optional)</NText>
                <NSelect
                  v-model:value="selectedActiveObservers"
                  multiple
                  clearable
                  size="small"
                  :options="observerOptions"
                  placeholder="All present in dataset"
                />
              </NGi>
            </NGrid>

            <NFlex align="center" :size="12" :wrap="true">
              <label style="cursor: pointer; padding: 9px 14px; border: 1px dashed #64748b; border-radius: 8px; display: inline-flex; align-items: center; gap: 8px">
                <NIcon size="18"><CloudUploadOutline /></NIcon>
                <span>{{ newFiles.length ? `${newFiles.length} file(s) ready` : 'Or Upload New Data File(s)...' }}</span>
                <input type="file" multiple accept=".csv,.tsv,.parquet,.xlsx,.npz,.npy,.h5ad,.h5,.pt" style="display: none" @change="onNewFileChange" />
              </label>
              <NButton :type="holdoutAvailable ? 'default' : 'primary'" :disabled="newFiles.length === 0" :loading="busy" @click="handleRunNewData">
                Run Calibrated Model on Uploaded File(s)
              </NButton>
              <NButton v-if="scoreResult" tag="a" :href="scoreResult.download_url" type="success" secondary>
                Download Full Scored Output
              </NButton>
            </NFlex>

            <NSpace v-if="scoreResult" vertical :size="12">
              <NFlex :size="10" :wrap="true" align="center">
                <NTag v-if="scoreResult.source_label" type="info" size="small">{{ scoreResult.source_label }}</NTag>
                <NTag type="success" size="small">Scored {{ scoreResult.n_rows }} samples</NTag>
                <NTag v-if="scoreResult.observers_used" size="small" :bordered="false">
                  Active: {{ scoreResult.observers_used.join(', ') }}
                </NTag>
                <NTag v-if="scoreResult.extreme_state_alerts !== undefined" type="warning" size="small">
                  Extreme-State Alerts: {{ scoreResult.extreme_state_alerts }}
                </NTag>
                <NTag v-if="scoreResult.observer_disagreement_alerts !== undefined" type="error" size="small">
                  Observer Disagreement Alerts: {{ scoreResult.observer_disagreement_alerts }}
                </NTag>
              </NFlex>

              <NFlex v-if="scoreResult.evaluation" :size="24" :wrap="true">
                <NStatistic
                  v-if="scoreResult.evaluation.r2 !== undefined"
                  label="Held-Out R²"
                  :value="scoreResult.evaluation.r2.toFixed(4)"
                />
                <NStatistic
                  v-if="scoreResult.evaluation.pearson !== undefined"
                  label="Pearson r"
                  :value="scoreResult.evaluation.pearson.toFixed(4)"
                />
                <NStatistic
                  v-if="scoreResult.evaluation.mrrmse !== undefined"
                  label="MRRMSE"
                  :value="scoreResult.evaluation.mrrmse.toFixed(4)"
                />
                <NStatistic
                  v-if="scoreResult.evaluation.rmse !== undefined"
                  label="Held-Out RMSE"
                  :value="scoreResult.evaluation.rmse.toFixed(4)"
                />
                <NStatistic
                  v-if="scoreResult.evaluation.ci95_coverage !== undefined"
                  label="95% CI Coverage"
                  :value="`${(scoreResult.evaluation.ci95_coverage * 100).toFixed(1)}%`"
                />
                <NStatistic
                  v-if="scoreResult.evaluation.accuracy !== undefined"
                  label="Held-Out Accuracy"
                  :value="`${(scoreResult.evaluation.accuracy * 100).toFixed(1)}%`"
                />
                <NStatistic
                  v-if="scoreResult.evaluation.macro_f1 !== undefined"
                  label="Macro F1"
                  :value="scoreResult.evaluation.macro_f1.toFixed(4)"
                />
              </NFlex>

              <FoldableSection v-if="holdoutScatterOption" title="Held-Out Predicted vs. Actual (2-Axis OOD Colored)" embedded>
                <EChartBox :option="holdoutScatterOption" :dark="darkMode" height="270px" />
              </FoldableSection>

              <FoldableSection title="Scored Sample Preview Table" :badge="`${scoreResult.preview_rows.length} shown`" embedded>
                <div style="overflow-x: auto">
                  <NDataTable :columns="scoreCols" :data="scoreResult.preview_rows" size="small" :max-height="300" :pagination="false" />
                </div>
              </FoldableSection>
            </NSpace>
          </NSpace>
        </NCard>
      </NTabPane>

      <!-- TAB 2: FAULT & EXTREME-EVENT SIMULATOR -->
      <NTabPane name="sandbox" tab="What-If Fault & Extreme-Event Simulator">
        <NCard size="small">
          <NSpace vertical :size="14">
            <NFlex :size="8" :wrap="true">
              <NButton size="small" secondary @click="quickFault('clean')">Reset Clean</NButton>
              <NButton size="small" secondary type="info" @click="quickFault('dropout')">Unplug 1 Observer</NButton>
              <NButton size="small" secondary type="error" @click="quickFault('glitch')">Inject 10σ Observer Glitch</NButton>
              <NButton size="small" secondary type="warning" @click="quickFault('extreme')">Simulate +4.5σ Physical Extreme</NButton>
              <NButton size="small" type="primary" :loading="busy" @click="runFaultSimulation">Run Simulation</NButton>
            </NFlex>

            <NGrid :cols="3" :x-gap="12" :y-gap="10" responsive="screen" item-responsive>
              <NGi span="3 m:1">
                <NCard size="small" embedded title="1. Online Observers">
                  <NCheckboxGroup v-model:value="faultControls.activeObservers">
                    <NSpace>
                      <NCheckbox v-for="o in report.recipe.observer_order" :key="o" :value="o" :label="o" />
                    </NSpace>
                  </NCheckboxGroup>
                </NCard>
              </NGi>
              <NGi span="3 m:1">
                <NCard size="small" embedded :title="`2. Single-Observer Glitch (${faultControls.glitchSigma}σ)`">
                  <NSelect v-model:value="faultControls.glitchObserver" size="small" :options="observerOptions" style="margin-bottom: 8px" />
                  <NSlider v-model:value="faultControls.glitchSigma" :min="0" :max="15" :step="1" />
                </NCard>
              </NGi>
              <NGi span="3 m:1">
                <NCard size="small" embedded :title="`3. Shared Extreme Shift (+${faultControls.regimeShiftSigma}σ)`">
                  <NSlider v-model:value="faultControls.regimeShiftSigma" :min="0" :max="8" :step="0.5" />
                </NCard>
              </NGi>
            </NGrid>

            <NSpace v-if="faultResult" vertical :size="12">
              <NFlex :size="24" :wrap="true">
                <NStatistic label="Mean Extreme-State Score" :value="faultResult.summary.mean_regime_ood" />
                <NStatistic label="Extreme-State Alert Rate" :value="`${(faultResult.summary.regime_alert_fraction * 100).toFixed(1)}%`" />
                <NStatistic label="Mean Disagreement Score" :value="faultResult.summary.mean_conflict_ood" />
                <NStatistic label="Glitch Alert Rate" :value="`${(faultResult.summary.conflict_alert_fraction * 100).toFixed(1)}%`" />
              </NFlex>
              <EChartBox v-if="faultOodOption" :option="faultOodOption" :dark="darkMode" height="270px" />
            </NSpace>
          </NSpace>
        </NCard>
      </NTabPane>
    </NTabs>

    <NFlex justify="space-between">
      <NButton @click="activeStep = 3">← Back to Analysis &amp; Plots</NButton>
      <NButton type="primary" @click="activeStep = 5">Next: Scientific Report &amp; Export →</NButton>
    </NFlex>
  </NSpace>
</template>
