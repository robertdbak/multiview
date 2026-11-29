<script setup lang="ts">
import { CloudUploadOutline } from '@vicons/ionicons5'
import { computed, ref } from 'vue'
import {
  NAlert,
  NButton,
  NCard,
  NCollapse,
  NCollapseItem,
  NDataTable,
  NFlex,
  NGi,
  NGrid,
  NIcon,
  NInput,
  NInputNumber,
  NP,
  NSelect,
  NSpace,
  NSwitch,
  NTabPane,
  NTabs,
  NTag,
  NText,
} from 'naive-ui'
import FoldableSection from '@/components/FoldableSection.vue'
import { useLabStore } from '@/composables/useLabStore'
import type { PresetCatalogItem } from '@/types/lab'

const {
  presets,
  selectedPresetId,
  session,
  draft,
  groupPreview,
  busy,
  selectPreset,
  uploadFiles,
  refreshGroupPreview,
  executeCalibrationAndAudit,
} = useLabStore()

const pickerTab = ref<string>('featured')
const stagedFiles = ref<File[]>([])
const joinMode = ref<string>('auto')
const joinOn = ref<string>('')
const timeCol = ref<string>('')
const toleranceSec = ref<number>(1.0)

const featuredPresets = computed(() => presets.value.filter((p) => p.category === 'featured'))
const guardrailPresets = computed(() => presets.value.filter((p) => p.category === 'guardrail'))
const isUpload = computed(() => Boolean(session.value && session.value.source_name.startsWith('upload:')))

const columnOptions = computed(() => {
  if (!session.value) return []
  return Object.entries(session.value.available_arrays).map(([name, shape]) => ({
    label: shape[1] > 1 ? `${name} (${shape[1]} ch)` : name,
    value: name,
  }))
})

const colStats = computed(() => session.value?.extra_meta?.column_stats ?? [])
const rawHygiene = computed(() => session.value?.extra_meta?.raw_data_hygiene ?? null)
const sampleRows = computed(() => session.value?.extra_meta?.sample_rows ?? [])
const sampleRowCols = computed(() =>
  sampleRows.value.length > 0 ? Object.keys(sampleRows.value[0]).map((k) => ({ title: k === 'row' ? '#' : k, key: k })) : [],
)

const statCols = [
  { title: 'Column / Matrix', key: 'name' },
  { title: 'Type', key: 'type', width: 95 },
  { title: 'Ch', key: 'channels', width: 65 },
  { title: 'Min', key: 'min', width: 85 },
  { title: 'Mean', key: 'mean', width: 85 },
  { title: 'Max', key: 'max', width: 85 },
  { title: 'Missing %', key: 'missing_pct', width: 95 },
  { title: 'Unit Hint', key: 'unit_hint', width: 95 },
  { title: 'Role', key: 'suggested_role', width: 130 },
]

const modeOptions = [
  { label: 'Predict Target(s) (Auto Regression / Classification)', value: 'predict' },
  { label: 'Calibrate & Denoise Only (Unsupervised — No y Needed)', value: 'calibrate' },
  { label: 'Translate Between Observers (Observer A -> Observer B)', value: 'translate' },
  { label: 'Discover Causal Graph & Simulate do() (Structure)', value: 'structure' },
  { label: 'Smooth, Forecast & Hollow-Shell Helix Test (Dynamics)', value: 'dynamics' },
]

const cvOptions = [
  { label: 'Single Holdout Split (Fastest)', value: 'holdout' },
  { label: '5-Fold Cross-Validation (K-Fold)', value: 'kfold' },
  { label: 'Leave-One-Group/Batch-Out (LOGO)', value: 'logo' },
  { label: 'Group K-Fold', value: 'group_kfold' },
  { label: 'Temporal Walk-Forward', value: 'walk_forward' },
]

const unitOptions = [
  { label: 'Linear (raw units)', value: 'linear' },
  { label: 'Log1p Counts / Absorbance (× → +)', value: 'log1p' },
  { label: 'Circular Degrees (0–360°)', value: 'deg' },
  { label: 'Circular Radians (0–2π)', value: 'rad' },
  { label: '24-Hour Clock (periodic:24)', value: 'periodic:24' },
]

const scalePolicyOptions = [
  { label: 'Scale: Per-Channel', value: 'per_channel' },
  { label: 'Scale: Isotropic (RMS)', value: 'isotropic' },
  { label: 'Scale: Poisson Shot', value: 'poisson_shot' },
]

const exposureOptions = [
  { label: 'Exposure: None', value: 'none' },
  { label: 'Exposure: Row Sum', value: 'row_sum' },
  { label: 'Exposure: CP10k (10,000)', value: 'cp10k' },
]

const sinkScrubOptions = [
  { label: 'Sink: Auto (V04)', value: 'auto' },
  { label: 'Sink: Always Scrub', value: 'true' },
  { label: 'Sink: Never Scrub', value: 'false' },
]

const kSharedOptions = [
  { label: 'Auto (Spectral / CV)', value: 'auto' },
  { label: 'K = 1', value: 1 },
  { label: 'K = 2', value: 2 },
  { label: 'K = 3', value: 3 },
  { label: 'K = 4', value: 4 },
  { label: 'K = 5', value: 5 },
  { label: 'K = 6', value: 6 },
  { label: 'K = 8', value: 8 },
  { label: 'K = 12', value: 12 },
]

const backendOptions = [
  { label: 'Auto (CUDA if available, else CPU)', value: 'auto' },
  { label: 'Pure-NumPy CPU', value: 'cpu' },
  { label: 'PyTorch CUDA GPU', value: 'cuda' },
]

const jointOptions = [
  { label: 'Auto (Gated by Check V08)', value: 'auto' },
  { label: 'Observer-Only (Strict, No Target in Latent)', value: 'force_false' },
  { label: 'Force Joint Target-Observer Fit', value: 'force_true' },
]

const harmonicOptions = [
  { label: 'Auto (Gated by Check V09)', value: 'auto' },
  { label: 'Linear Readout Only', value: 'force_linear' },
  { label: 'Force Curved H4 Harmonic Readout', value: 'force_harmonic' },
]

const studentTOptions = [
  { label: 'Auto (Gated by Check V10)', value: 'auto' },
  { label: 'Gaussian Only (No Spike Downweighting)', value: 'force_gaussian' },
  { label: 'Force Heavy-Tailed Student-t', value: 'force_student_t' },
]

function onFileInputChange(ev: Event): void {
  const input = ev.target as HTMLInputElement
  if (input.files && input.files.length > 0) {
    stagedFiles.value = Array.from(input.files)
  }
}

async function handleUploadStaged(): Promise<void> {
  if (stagedFiles.value.length === 0) return
  await uploadFiles(stagedFiles.value, {
    joinMode: joinMode.value,
    joinOn: joinOn.value.trim() || undefined,
    timeCol: timeCol.value.trim() || undefined,
    toleranceSec: toleranceSec.value,
  })
}

function addObserver(): void {
  draft.observers.push({
    name: `Observer_${draft.observers.length + 1}`,
    columns: [],
    unit: 'linear',
    scale_policy: 'per_channel',
    exposure: 'none',
    scrub_sink: 'auto',
  })
}

function removeObserver(idx: number): void {
  draft.observers.splice(idx, 1)
}

function isSelected(item: PresetCatalogItem): boolean {
  return !isUpload.value && selectedPresetId.value === item.dataset_id
}
</script>

<template>
  <NSpace vertical :size="16">
    <!-- STEP 1A: PRESETS & MULTI-FILE UPLOAD -->
    <FoldableSection
      title="Step 1A · Load Scientific Data or Explore a Showcase"
      :badge="session ? session.domain : undefined"
      :subtitle="session ? session.title : undefined"
    >
      <NTabs v-model:value="pickerTab" type="segment" size="small">
        <NTabPane name="featured" tab="Scientific Showcases (OpenProblems.bio, Lab, Time-Series, Embeddings)">
          <NGrid :cols="3" :x-gap="12" :y-gap="12" responsive="screen" item-responsive style="margin-top: 10px">
            <NGi v-for="item in featuredPresets" :key="item.dataset_id" span="3 m:1">
              <NCard
                hoverable
                size="small"
                :embedded="!isSelected(item)"
                style="height: 100%; cursor: pointer"
                @click="selectPreset(item.dataset_id)"
              >
                <NSpace vertical :size="6">
                  <NFlex justify="space-between" align="center">
                    <NTag size="tiny" :type="isSelected(item) ? 'success' : 'info'" round>{{ item.domain }}</NTag>
                    <NTag size="tiny" :type="isSelected(item) ? 'success' : 'default'" :bordered="false">
                      {{ isSelected(item) ? 'Loaded' : item.highlight_badge }}
                    </NTag>
                  </NFlex>
                  <NText strong>{{ item.title }}</NText>
                  <NText depth="3" style="font-size: 12px">{{ item.subtitle }}</NText>
                </NSpace>
              </NCard>
            </NGi>
          </NGrid>
        </NTabPane>

        <NTabPane name="guardrail" tab="Validity Auto-Fix Demos (360°, Clones, Spikes, Batch Leak)">
          <NGrid :cols="2" :x-gap="12" :y-gap="12" responsive="screen" item-responsive style="margin-top: 10px">
            <NGi v-for="item in guardrailPresets" :key="item.dataset_id" span="2 m:1">
              <NCard
                hoverable
                size="small"
                :embedded="!isSelected(item)"
                style="height: 100%; cursor: pointer"
                @click="selectPreset(item.dataset_id)"
              >
                <NSpace vertical :size="6">
                  <NFlex justify="space-between" align="center">
                    <NTag size="tiny" type="warning" round>{{ item.domain }}</NTag>
                    <NTag size="tiny" :type="isSelected(item) ? 'success' : 'default'">
                      {{ isSelected(item) ? 'Loaded' : item.highlight_badge }}
                    </NTag>
                  </NFlex>
                  <NText strong>{{ item.title }}</NText>
                  <NText depth="3" style="font-size: 12px">{{ item.subtitle }}</NText>
                </NSpace>
              </NCard>
            </NGi>
          </NGrid>
        </NTabPane>

        <NTabPane name="upload" tab="Upload Your Own Data (Single or Multi-File)">
          <NSpace vertical :size="12" style="margin-top: 10px">
            <NAlert type="info" :show-icon="false">
              Supports <strong>.csv, .tsv, .parquet, .xlsx, .h5ad, .h5, .npz, .npy, .pt</strong> (single file or multi-file alignment by Sample ID or nearest timestamp).
              Pass raw measurements where possible; duplicate normalized, PCA, or HVG slots are skipped automatically by Check V00.
            </NAlert>
            <NFlex align="center" :size="12" :wrap="true">
              <label style="cursor: pointer; padding: 10px 16px; border: 1px dashed #64748b; border-radius: 8px; display: inline-flex; align-items: center; gap: 8px">
                <NIcon size="20"><CloudUploadOutline /></NIcon>
                <span>{{ stagedFiles.length ? `${stagedFiles.length} file(s) chosen` : 'Choose 1 or Multiple Data Files...' }}</span>
                <input
                  type="file"
                  multiple
                  accept=".csv,.tsv,.txt,.parquet,.pq,.xlsx,.npz,.npy,.h5ad,.h5,.hdf5,.pt,.pth"
                  style="display: none"
                  @change="onFileInputChange"
                />
              </label>
              <NSelect
                v-if="stagedFiles.length > 1"
                v-model:value="joinMode"
                style="width: 210px"
                size="small"
                :options="[
                  { label: 'Auto-Detect Join', value: 'auto' },
                  { label: 'Join on Sample ID', value: 'id' },
                  { label: 'Nearest Timestamp (asof)', value: 'asof' },
                  { label: 'Same Row Order', value: 'row' },
                ]"
              />
              <NInput v-if="stagedFiles.length > 1 && joinMode === 'id'" v-model:value="joinOn" size="small" placeholder="ID column (e.g. sample_id)" style="width: 190px" />
              <NInput v-if="stagedFiles.length > 1 && joinMode === 'asof'" v-model:value="timeCol" size="small" placeholder="Time column (e.g. timestamp)" style="width: 190px" />
              <NInputNumber v-if="stagedFiles.length > 1 && joinMode === 'asof'" v-model:value="toleranceSec" size="small" :min="0.001" :step="0.5" style="width: 140px">
                <template #suffix>s</template>
              </NInputNumber>
              <NButton type="primary" :disabled="stagedFiles.length === 0" :loading="busy" @click="handleUploadStaged">
                Load &amp; Profile
              </NButton>
            </NFlex>
            <div v-if="stagedFiles.length > 0">
              <NTag v-for="f in stagedFiles" :key="f.name" size="small" style="margin-right: 6px">{{ f.name }}</NTag>
            </div>
          </NSpace>
        </NTabPane>
      </NTabs>
    </FoldableSection>

    <!-- STEP 1B: INSPECT & CONFIGURE OBSERVERS -->
    <FoldableSection
      v-if="session"
      :title="`Step 1B · Configure Observers & Scientific Goal — ${session.title}`"
      :badge="`${session.n_rows} aligned samples`"
    >
      <NSpace vertical :size="14">
        <NP depth="3" style="margin: 0">{{ session.scientific_story }}</NP>

        <NAlert
          v-if="rawHygiene"
          :type="rawHygiene.is_clean_raw ? 'success' : 'warning'"
          :title="rawHygiene.is_clean_raw ? 'Check V00: Raw inputs verified' : 'Check V00: Pre-processed slot detected'"
          :show-icon="false"
        >
          <NFlex justify="space-between" align="center" :wrap="true" :size="10">
            <div style="font-size: 13px; flex: 1">{{ rawHygiene.summary }}</div>
            <NFlex align="center" :size="8">
              <NText strong style="font-size: 12px">Require raw inputs (Check V00):</NText>
              <NSwitch v-model:value="draft.enforce_raw_data" size="small">
                <template #checked>Enforced</template>
                <template #unchecked>Warn</template>
              </NSwitch>
            </NFlex>
          </NFlex>
          <div v-if="rawHygiene.recommendation" style="font-size: 12px; margin-top: 6px; opacity: 0.92">
            <strong>Action:</strong> {{ rawHygiene.recommendation }}
          </div>
        </NAlert>

        <NGrid :cols="3" :x-gap="14" :y-gap="12" responsive="screen" item-responsive>
          <NGi span="3 m:1">
            <NText depth="3" style="font-size: 12px">Scientific Mode</NText>
            <NSelect v-model:value="draft.mode" :options="modeOptions" size="small" />
          </NGi>
          <NGi span="3 m:1">
            <NText depth="3" style="font-size: 12px">Target Column(s) (Optional — Supports Multi-Output)</NText>
            <NSelect
              v-model:value="draft.target_columns"
              multiple
              filterable
              clearable
              size="small"
              :options="columnOptions"
              placeholder="Leave empty for unsupervised calibration"
              @update:value="refreshGroupPreview"
            />
          </NGi>
          <NGi span="3 m:1">
            <NText depth="3" style="font-size: 12px">Cross-Validation Strategy</NText>
            <NSelect v-model:value="draft.cv_strategy" :options="cvOptions" size="small" />
          </NGi>
        </NGrid>

        <!-- Observer Cards -->
        <NSpace vertical :size="8">
          <NFlex justify="space-between" align="center">
            <NText strong>Imperfect Observers ({{ draft.observers.length }} configured — need ≥ 3 independent for exact separation)</NText>
            <NButton size="tiny" secondary @click="addObserver">+ Add Observer</NButton>
          </NFlex>
          <NGrid :cols="2" :x-gap="10" :y-gap="10" responsive="screen" item-responsive>
            <NGi v-for="(obs, idx) in draft.observers" :key="idx" span="2 m:1">
              <NCard size="small" embedded>
                <NSpace vertical :size="8">
                  <NFlex justify="space-between" align="center" :size="6" :wrap="true">
                    <NInput v-model:value="obs.name" size="small" style="flex: 1; min-width: 120px" placeholder="Observer name" />
                    <NSelect v-model:value="obs.unit" size="small" :options="unitOptions" style="width: 205px" />
                    <NSelect v-model:value="obs.scale_policy" size="small" :options="scalePolicyOptions" style="width: 155px" />
                    <NSelect v-model:value="obs.exposure" size="small" :options="exposureOptions" style="width: 145px" />
                    <NSelect v-model:value="obs.scrub_sink" size="small" :options="sinkScrubOptions" style="width: 130px" />
                    <NButton size="tiny" quaternary type="error" :disabled="draft.observers.length <= 1" @click="removeObserver(idx)">
                      Remove
                    </NButton>
                  </NFlex>
                  <NSelect
                    v-model:value="obs.columns"
                    multiple
                    filterable
                    size="small"
                    :options="columnOptions"
                    placeholder="Select columns or matrix for this Observer"
                  />
                </NSpace>
              </NCard>
            </NGi>
          </NGrid>
        </NSpace>

        <!-- Group Roles & Advanced Controls -->
        <NCollapse>
          <NCollapseItem title="Group Roles (Holdout, Batch Offsets, Environments, Physics Baseline, Timestamps & Missing Data)" name="roles">
            <NGrid :cols="3" :x-gap="12" :y-gap="10" responsive="screen" item-responsive>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Holdout Group ID (kept disjoint in train/test)</NText>
                <NSelect v-model:value="draft.holdout_groups_column" clearable filterable size="small" :options="columnOptions" @update:value="refreshGroupPreview" />
              </NGi>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Batch / Run / Plate ID (nuisance offset removal)</NText>
                <NSelect v-model:value="draft.batch_groups_column" clearable filterable size="small" :options="columnOptions" @update:value="refreshGroupPreview" />
              </NGi>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Environment / Perturbation ID (for Causal DAG)</NText>
                <NSelect v-model:value="draft.env_groups_column" clearable filterable size="small" :options="columnOptions" />
              </NGi>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Physics / Known Baseline Prior</NText>
                <NSelect v-model:value="draft.baseline_prior_column" clearable filterable size="small" :options="columnOptions" />
              </NGi>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Timestamp / Sequence Column</NText>
                <NSelect v-model:value="draft.timestamps_column" clearable filterable size="small" :options="columnOptions" />
              </NGi>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Missing Value Policy</NText>
                <NSelect
                  v-model:value="draft.nan_policy"
                  size="small"
                  :options="[
                    { label: 'Strict (stop on NaNs)', value: 'raise' },
                    { label: 'Rubin Marginalization (exact per-row NaN)', value: 'marginalize' },
                  ]"
                />
              </NGi>
            </NGrid>
          </NCollapseItem>

          <NCollapseItem title="Modeling & Solver Options (Shared Rank K, Backend, Joint, Harmonic H4, Student-t, CV Folds & Split)" name="solver">
            <NGrid :cols="3" :x-gap="12" :y-gap="10" responsive="screen" item-responsive>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Shared Latent Rank (K)</NText>
                <NSelect v-model:value="draft.k_shared" size="small" :options="kSharedOptions" />
              </NGi>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Compute Backend</NText>
                <NSelect v-model:value="draft.backend" size="small" :options="backendOptions" />
              </NGi>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Joint Target-Observer Fit (V08)</NText>
                <NSelect v-model:value="draft.allow_joint" size="small" :options="jointOptions" />
              </NGi>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Curved H4 Harmonic Readout (V09)</NText>
                <NSelect v-model:value="draft.allow_harmonic" size="small" :options="harmonicOptions" />
              </NGi>
              <NGi span="3 m:1">
                <NText depth="3" style="font-size: 12px">Spike-Resistant Student-t Weights (V10)</NText>
                <NSelect v-model:value="draft.allow_student_t" size="small" :options="studentTOptions" />
              </NGi>
              <NGi span="3 m:1">
                <NFlex :size="8">
                  <div style="flex: 1">
                    <NText depth="3" style="font-size: 12px">CV Folds</NText>
                    <NInputNumber v-model:value="draft.cv_folds" size="small" :min="2" :max="20" />
                  </div>
                  <div style="flex: 1">
                    <NText depth="3" style="font-size: 12px">Holdout Fraction</NText>
                    <NInputNumber v-model:value="draft.test_fraction" size="small" :min="0.1" :max="0.5" :step="0.05" />
                  </div>
                </NFlex>
              </NGi>
            </NGrid>
          </NCollapseItem>

          <NCollapseItem title="Inspect Raw Data Profile & Sample Rows" name="inspect">
            <NSpace vertical :size="12">
              <NDataTable :columns="statCols" :data="colStats" size="small" :max-height="240" :pagination="false" />
              <NDataTable v-if="sampleRows.length > 0" :columns="sampleRowCols" :data="sampleRows" size="small" :pagination="false" />
            </NSpace>
          </NCollapseItem>
        </NCollapse>

        <NAlert v-if="groupPreview.danger" type="warning" title="Batch Offset Leak Warning (Check V05 Will Protect You)">
          <code>{{ draft.batch_groups_column }}</code> absorbs
          <strong>{{ (groupPreview.target_icc * 100).toFixed(1) }}%</strong> of target variance (holdout purity:
          {{ (groupPreview.holdout_purity * 100).toFixed(0) }}%). Check V05 will automatically disable batch demeaning so your target signal is preserved.
        </NAlert>

        <NFlex justify="end">
          <NButton type="primary" size="large" :loading="busy" @click="executeCalibrationAndAudit(2)">
            Calibrate Observers &amp; Run Validity Audit (V00–V13) →
          </NButton>
        </NFlex>
      </NSpace>
    </FoldableSection>
  </NSpace>
</template>
