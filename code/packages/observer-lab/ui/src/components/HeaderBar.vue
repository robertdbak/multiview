<script setup lang="ts">
import { ref } from 'vue'
import { NButton, NFlex, NLayoutHeader, NSpace, NSwitch, NTag, NText } from 'naive-ui'
import { useLabStore } from '@/composables/useLabStore'
import { compileTypstToPdf, downloadBytes } from '@/utils/typstWasm'

const { darkMode, capabilities, report, exportManifest, activeStep, errorBanner } = useLabStore()
const grabbingPdf = ref<boolean>(false)

async function grabPdfNow(): Promise<void> {
  if (!exportManifest.value?.report_typst) return
  grabbingPdf.value = true
  try {
    const pdfBytes = await compileTypstToPdf(
      exportManifest.value.report_typst,
      exportManifest.value.typst_figures,
    )
    const slug = report.value?.study_name || 'observer_report'
    downloadBytes(pdfBytes, `${slug}_report.pdf`, 'application/pdf')
  } catch (err) {
    errorBanner.value = err instanceof Error ? err.message : String(err)
  } finally {
    grabbingPdf.value = false
  }
}
</script>

<template>
  <NLayoutHeader bordered style="padding: 10px 16px">
    <NFlex justify="space-between" align="center" :wrap="true" :size="10">
      <NFlex align="center" :size="8" :wrap="true">
        <NText strong style="font-size: 17px; letter-spacing: -0.02em">Observer Lab</NText>
        <NTag size="small" type="info" round>Algebra for Imperfect Observers</NTag>
        <NTag v-if="capabilities?.cuda_gpu_available" size="small" type="success" round>
          CUDA: {{ capabilities.cuda_device_name }}
        </NTag>
        <NTag v-else size="small" :bordered="false" round>Pure-NumPy / CPU Ready</NTag>
      </NFlex>

      <NSpace align="center" :size="8" :wrap="true">
        <NButton v-if="report" size="small" secondary type="info" @click="activeStep = 4">
          Held-Out / New Data
        </NButton>
        <NButton
          v-if="exportManifest?.report_typst"
          size="small"
          type="primary"
          :loading="grabbingPdf"
          @click="grabPdfNow"
        >
          Download PDF
        </NButton>
        <NSwitch v-model:value="darkMode" size="small">
          <template #checked>Dark</template>
          <template #unchecked>Light</template>
        </NSwitch>
      </NSpace>
    </NFlex>
  </NLayoutHeader>
</template>
