<script setup lang="ts">
import { computed, onMounted } from 'vue'
import {
  darkTheme,
  NAlert,
  NCard,
  NConfigProvider,
  NFlex,
  NGlobalStyle,
  NLayout,
  NLayoutContent,
  NSpace,
  NStep,
  NSteps,
  NTag,
} from 'naive-ui'
import HeaderBar from '@/components/HeaderBar.vue'
import Workspace1Data from '@/components/Workspace1Data.vue'
import Workspace2Calibration from '@/components/Workspace2Calibration.vue'
import Workspace3Analysis from '@/components/Workspace3Analysis.vue'
import Workspace4Deploy from '@/components/Workspace4Deploy.vue'
import Workspace5Report from '@/components/Workspace5Report.vue'
import { useLabStore } from '@/composables/useLabStore'

const { darkMode, activeStep, report, draft, errorBanner, initialize } = useLabStore()
const theme = computed(() => (darkMode.value ? darkTheme : null))

function handleStepChange(step: number): void {
  if (step > 1 && !report.value) return
  activeStep.value = step
}

onMounted(() => {
  void initialize()
})
</script>

<template>
  <NConfigProvider :theme="theme">
    <NGlobalStyle />
    <NLayout style="min-height: 100vh">
      <HeaderBar />
      <NLayoutContent content-style="padding: 14px 16px; max-width: 1380px; margin: 0 auto;">
        <NSpace vertical :size="14">
          <!-- Subtle raw-data status strip -->
          <div
            :style="{
              borderRadius: '8px',
              padding: '8px 14px',
              border: report?.overall_status === 'blocked'
                ? '1px solid rgba(239, 68, 68, 0.45)'
                : (darkMode ? '1px solid rgba(148, 163, 184, 0.22)' : '1px solid #e2e8f0'),
              background: darkMode ? 'rgba(30, 41, 59, 0.55)' : '#f8fafc',
            }"
          >
            <NFlex justify="space-between" align="center" :wrap="true" :size="10">
              <div
                :style="{
                  fontSize: '13px',
                  lineHeight: 1.4,
                  color: darkMode ? '#cbd5e1' : '#475569',
                }"
              >
                <strong :style="{ color: darkMode ? '#f1f5f9' : '#0f172a' }">Raw-measurement calibration:</strong>
                Separates shared signal from instrument noise directly on un-normalized channels; duplicate pre-processed slots (Z-scored, PCA, HVG) are skipped by Check V00.
              </div>
              <NTag size="small" :type="draft.enforce_raw_data ? 'info' : 'default'" :bordered="false" round>
                {{ draft.enforce_raw_data ? 'Check V00: Strict' : 'Check V00: Warn only' }}
              </NTag>
            </NFlex>
          </div>

          <NAlert
            v-if="report?.overall_status === 'blocked'"
            type="warning"
            title="Calibration paused by Check V00"
          >
            One or more inputs appear pre-normalized or reduced (see Check <strong>V00</strong> in Calibration). Pass raw measurements or switch Check V00 to Warn in Step 1.
          </NAlert>

          <NAlert v-if="errorBanner" type="error" closable title="Attention Needed" @close="errorBanner = null">
            {{ errorBanner }}
          </NAlert>

          <NCard size="small" content-style="overflow-x: auto; padding: 10px 12px;">
            <div style="min-width: 640px">
              <NSteps :current="activeStep" size="small" @update:current="handleStepChange">
                <NStep title="1. Data & Observers" description="Load, join & roles" />
                <NStep title="2. Calibration" description="SNR, Ψ, V01–V13" :disabled="!report" />
                <NStep title="3. Analysis" description="Plots, CV, Helix, DAG" :disabled="!report" />
                <NStep title="4. Held-Out / New" description="Score, Translate, Faults" :disabled="!report" />
                <NStep title="5. Typst PDF" description="WASM PDF + Bundle" :disabled="!report" />
              </NSteps>
            </div>
          </NCard>

          <Workspace1Data v-if="activeStep === 1" />
          <Workspace2Calibration v-else-if="activeStep === 2" />
          <Workspace3Analysis v-else-if="activeStep === 3" />
          <Workspace4Deploy v-else-if="activeStep === 4" />
          <Workspace5Report v-else-if="activeStep === 5" />
        </NSpace>
      </NLayoutContent>
    </NLayout>
  </NConfigProvider>
</template>
