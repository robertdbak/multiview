<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import {
  NAlert,
  NButton,
  NCode,
  NEmpty,
  NFlex,
  NGi,
  NGrid,
  NInput,
  NSpace,
  NSpin,
  NTabPane,
  NTabs,
  NTag,
  NText,
} from 'naive-ui'
import { getBundleZipUrl, getTypstReportUrl } from '@/api/client'
import FoldableSection from '@/components/FoldableSection.vue'
import { useLabStore } from '@/composables/useLabStore'
import { compileTypstToPdf, compileTypstToSvg, downloadBytes } from '@/utils/typstWasm'

const { report, session, exportManifest, scoreResult, busy, activeStep, saveArtifactsToDisk } = useLabStore()

const isCompactScreen = typeof window !== 'undefined' && window.innerWidth < 960
const targetDir = ref<string>('')
const typstSource = ref<string>('')
const renderedSvg = ref<string>('')
const pdfObjectUrl = ref<string | null>(null)
const pdfSizeKb = ref<number | null>(null)
const compiling = ref<boolean>(false)
const buildingPdf = ref<boolean>(false)
const compileError = ref<string | null>(null)
const compileMs = ref<number | null>(null)

const zipUrl = computed(() => (session.value ? getBundleZipUrl(session.value.session_id) : '#'))
const typUrl = computed(() => (session.value ? getTypstReportUrl(session.value.session_id) : '#'))
const studySlug = computed(() => report.value?.study_name || 'observer_report')
const figureList = computed(() => Object.keys(exportManifest.value?.typst_figures ?? {}))

function clearCachedPdf(): void {
  if (pdfObjectUrl.value) {
    URL.revokeObjectURL(pdfObjectUrl.value)
    pdfObjectUrl.value = null
    pdfSizeKb.value = null
  }
}

async function compilePreview(): Promise<void> {
  if (!typstSource.value.trim()) return
  compiling.value = true
  compileError.value = null
  clearCachedPdf()
  const t0 = performance.now()
  try {
    const figs = exportManifest.value?.typst_figures
    renderedSvg.value = await compileTypstToSvg(typstSource.value, figs)
    const pdfBytes = await compileTypstToPdf(typstSource.value, figs)
    pdfObjectUrl.value = URL.createObjectURL(new Blob([new Uint8Array(pdfBytes)], { type: 'application/pdf' }))
    pdfSizeKb.value = Math.max(1, Math.round(pdfBytes.length / 1024))
    compileMs.value = Math.round(performance.now() - t0)
  } catch (err) {
    compileError.value = err instanceof Error ? err.message : String(err)
  } finally {
    compiling.value = false
  }
}

async function buildAndDownloadPdf(): Promise<void> {
  if (!typstSource.value.trim()) return
  buildingPdf.value = true
  compileError.value = null
  try {
    const pdfBytes = await compileTypstToPdf(typstSource.value, exportManifest.value?.typst_figures)
    clearCachedPdf()
    pdfObjectUrl.value = URL.createObjectURL(new Blob([new Uint8Array(pdfBytes)], { type: 'application/pdf' }))
    pdfSizeKb.value = Math.max(1, Math.round(pdfBytes.length / 1024))
    downloadBytes(pdfBytes, `${studySlug.value}_report.pdf`, 'application/pdf')
  } catch (err) {
    compileError.value = err instanceof Error ? err.message : String(err)
  } finally {
    buildingPdf.value = false
  }
}

function downloadSvg(): void {
  if (!renderedSvg.value) return
  downloadBytes(renderedSvg.value, `${studySlug.value}_report.svg`, 'image/svg+xml')
}

function downloadTypSource(): void {
  if (!typstSource.value) return
  downloadBytes(typstSource.value, `${studySlug.value}_report.typ`, 'text/plain; charset=utf-8')
}

function resetTypstSource(): void {
  typstSource.value = exportManifest.value?.report_typst ?? ''
  void compilePreview()
}

onBeforeUnmount(() => {
  clearCachedPdf()
})

watch(
  () => exportManifest.value?.report_typst,
  (nextTyp) => {
    if (nextTyp) {
      typstSource.value = nextTyp
      void compilePreview()
    }
  },
  { immediate: true },
)
</script>

<template>
  <NEmpty v-if="!report || !exportManifest" description="Calibrate your Observers in Step 1 to generate your Typst paper & bundle." />
  <NSpace v-else vertical :size="14">
    <!-- WEBASSEMBLY TYPST STUDIO -->
    <FoldableSection
      title="In-Browser WebAssembly Typst Paper Builder"
      :badge="scoreResult ? `Lead: ${scoreResult.source_label || 'Held-Out / Provided Data'}` : 'Calibration Holdout'"
      :badge-type="scoreResult ? 'success' : 'info'"
    >
      <template #header-extra>
        <NFlex :size="6" :wrap="true" align="center">
          <NTag v-if="compileMs !== null" size="tiny" type="success" :bordered="false">
            {{ compileMs }} ms{{ pdfSizeKb ? ` · ${pdfSizeKb} KB PDF` : '' }}
          </NTag>
          <NButton size="small" type="primary" :loading="buildingPdf || compiling" @click="buildAndDownloadPdf">
            Download PDF
          </NButton>
          <NButton v-if="pdfObjectUrl" tag="a" :href="pdfObjectUrl" target="_blank" rel="noopener" size="small" secondary type="info">
            Open PDF Tab
          </NButton>
          <NButton size="small" secondary :loading="compiling" @click="compilePreview">
            Recompile
          </NButton>
          <NButton size="small" secondary :disabled="!renderedSvg" @click="downloadSvg">
            SVG
          </NButton>
          <NButton size="small" secondary @click="downloadTypSource">
            .typ
          </NButton>
        </NFlex>
      </template>

      <NSpace vertical :size="12">
        <NAlert v-if="!scoreResult" type="info" :show-icon="false">
          <NFlex justify="space-between" align="center" :wrap="true" :size="8">
            <NText>
              Currently reporting the calibration holdout. Score the held-out cohort or your own new dataset in Step 4 to promote those external results to Section 1 of the paper automatically.
            </NText>
            <NButton size="tiny" type="primary" secondary @click="activeStep = 4">
              Go to Step 4: Score Held-Out / New Data →
            </NButton>
          </NFlex>
        </NAlert>

        <NFlex v-if="figureList.length > 0" align="center" :size="6" :wrap="true">
          <NText depth="3" style="font-size: 12px">Mounted WASM Figures:</NText>
          <NTag v-for="fp in figureList" :key="fp" size="tiny" :bordered="false">{{ fp }}</NTag>
          <NButton size="tiny" quaternary @click="resetTypstSource">Reset Source</NButton>
        </NFlex>

        <NAlert v-if="compileError" type="error" title="Typst WebAssembly Compilation Error">
          <pre style="margin: 0; white-space: pre-wrap; font-size: 12px">{{ compileError }}</pre>
        </NAlert>

        <NGrid :cols="2" :x-gap="14" :y-gap="14" responsive="screen" item-responsive>
          <NGi span="2 m:1">
            <FoldableSection
              title="Editable Typst Source (report.typ)"
              subtitle="Click to expand editor"
              :default-open="!isCompactScreen"
              embedded
            >
              <NInput
                v-model:value="typstSource"
                type="textarea"
                :rows="24"
                style="font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px"
              />
            </FoldableSection>
          </NGi>

          <NGi span="2 m:1">
            <FoldableSection title="Live WebAssembly Paper Preview" :default-open="true" embedded>
              <NSpin :show="compiling">
                <div
                  style="
                    background: #ffffff;
                    color: #0f172a;
                    border: 1px solid #cbd5e1;
                    border-radius: 8px;
                    padding: 12px;
                    min-height: 460px;
                    max-height: 620px;
                    overflow: auto;
                    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
                  "
                >
                  <div v-if="renderedSvg" class="typst-svg-preview" v-html="renderedSvg" />
                  <NText v-else depth="3">Click "Recompile" to render via WebAssembly Typst.</NText>
                </div>
              </NSpin>
            </FoldableSection>
          </NGi>
        </NGrid>
      </NSpace>
    </FoldableSection>

    <!-- REPRODUCIBLE BUNDLE & CODE EXPORT -->
    <FoldableSection
      title="Reproducible Study Bundle & Runtime Package"
      :badge="exportManifest.has_npz_runtime ? 'Includes runtime.py + model.npz' : 'Includes Recipe + Calibration Bundle'"
      :badge-type="exportManifest.has_npz_runtime ? 'success' : 'info'"
      :default-open="!isCompactScreen"
    >
      <NSpace vertical :size="14">
        <NFlex align="center" :size="10" :wrap="true">
          <NButton tag="a" :href="zipUrl" type="primary">
            Download Complete Study Package (.zip)
          </NButton>
          <NButton tag="a" :href="typUrl" secondary>
            Download Raw report.typ
          </NButton>
          <NInput
            v-model:value="targetDir"
            placeholder="Or save subfolder inside export root (e.g. my_openproblems_run)"
            style="min-width: 220px; flex: 1"
          />
          <NButton secondary :disabled="!targetDir.trim()" :loading="busy" @click="saveArtifactsToDisk(targetDir.trim())">
            Save to Disk
          </NButton>
        </NFlex>

        <NAlert v-if="exportManifest.output_dir && !exportManifest.output_dir.startsWith('(')" type="success" title="Saved to Disk">
          Wrote {{ exportManifest.files_written.length }} files into <code>{{ exportManifest.output_dir }}</code>.
        </NAlert>

        <NTabs type="line" animated>
          <NTabPane name="py" tab="run_locked_observer.py">
            <NCode :code="exportManifest.solve_script_py" language="python" word-wrap />
          </NTabPane>
          <NTabPane name="json" tab="observer_recipe.json">
            <NCode :code="exportManifest.recipe_json" language="json" word-wrap />
          </NTabPane>
        </NTabs>
      </NSpace>
    </FoldableSection>

    <NFlex justify="start">
      <NButton @click="activeStep = 4">← Back to Held-Out / New Data</NButton>
    </NFlex>
  </NSpace>
</template>

<style scoped>
.typst-svg-preview :deep(svg) {
  width: 100%;
  height: auto;
  display: block;
}
</style>
