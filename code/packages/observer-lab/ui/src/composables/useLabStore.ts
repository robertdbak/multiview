import { reactive, ref } from 'vue'
import {
  fetchGroupPreview,
  fetchHealth,
  fetchPresets,
  loadPresetSession,
  queryIntervention,
  requestExport,
  runStudyAudit,
  scoreHoldoutDataset,
  scoreNewDataset,
  simulateFaultScenario,
  uploadDatasetFiles,
} from '@/api/client'
import type {
  CVStrategy,
  EnvironmentCapabilities,
  ExportManifest,
  ObserverConfig,
  ObserverReport,
  PresetCatalogItem,
  ScoreNewResult,
  SessionSummary,
  StudyMode,
} from '@/types/lab'

const darkMode = ref<boolean>(false)
const activeStep = ref<number>(1)
const busy = ref<boolean>(false)
const errorBanner = ref<string | null>(null)
const capabilities = ref<EnvironmentCapabilities | null>(null)
const presets = ref<PresetCatalogItem[]>([])
const selectedPresetId = ref<string>('openproblems_cite_modality')
const session = ref<SessionSummary | null>(null)
const report = ref<ObserverReport | null>(null)
const exportManifest = ref<ExportManifest | null>(null)
const scoreResult = ref<ScoreNewResult | null>(null)
const faultResult = ref<{ summary: Record<string, number>; series: Record<string, unknown>[] } | null>(null)
const interventionResult = ref<{ do: Record<string, any>; conditional: Record<string, any> } | null>(null)

const groupPreview = ref<{
  has_batch_groups: boolean
  target_icc: number
  holdout_purity: number
  danger: boolean
}>({ has_batch_groups: false, target_icc: 0, holdout_purity: 0, danger: false })

const draft = reactive({
  study_name: 'openproblems_cite_modality',
  mode: 'predict' as StudyMode,
  observers: [] as ObserverConfig[],
  target_columns: [] as string[],
  holdout_groups_column: null as string | null,
  batch_groups_column: null as string | null,
  env_groups_column: null as string | null,
  baseline_prior_column: null as string | null,
  timestamps_column: null as string | null,
  backend: 'auto' as 'auto' | 'cpu' | 'cuda',
  nan_policy: 'raise' as 'raise' | 'marginalize',
  k_shared: 'auto' as number | 'auto',
  allow_joint: 'auto' as 'auto' | 'force_false' | 'force_true',
  allow_harmonic: 'auto' as 'auto' | 'force_linear' | 'force_harmonic',
  allow_student_t: 'auto' as 'auto' | 'force_gaussian' | 'force_student_t',
  cv_strategy: 'holdout' as CVStrategy,
  cv_folds: 5,
  test_fraction: 0.25,
  enforce_raw_data: true,
})

const faultControls = reactive({
  activeObservers: [] as string[],
  glitchObserver: null as string | null,
  glitchSigma: 0,
  regimeShiftSigma: 0,
})

function applySessionToDraft(summary: SessionSummary): void {
  session.value = summary
  report.value = null
  exportManifest.value = null
  scoreResult.value = null
  faultResult.value = null
  interventionResult.value = null

  draft.study_name = summary.source_name.replace(/^(preset|upload):/, '').replace(/\.[^.]+$/, '')
  draft.mode = summary.default_mode
  draft.observers = summary.suggested_observers.map((o) => ({
    scale_policy: 'per_channel',
    exposure: 'none',
    ...o,
    columns: [...o.columns],
  }))
  draft.target_columns = [...summary.suggested_targets]
  draft.holdout_groups_column = summary.suggested_holdout_groups
  draft.batch_groups_column = summary.suggested_batch_groups
  draft.env_groups_column = summary.suggested_env_groups
  draft.baseline_prior_column = summary.suggested_baseline_prior
  draft.timestamps_column = summary.suggested_timestamps
  draft.cv_strategy = summary.recommended_cv || 'holdout'
  draft.k_shared = 'auto'
  draft.allow_joint = 'auto'
  draft.allow_harmonic = 'auto'
  draft.allow_student_t = 'auto'

  faultControls.activeObservers = draft.observers.map((o) => o.name)
  faultControls.glitchObserver = draft.observers[0]?.name ?? null
  faultControls.glitchSigma = 0
  faultControls.regimeShiftSigma = 0
}

export function useLabStore() {
  async function initialize(): Promise<void> {
    busy.value = true
    errorBanner.value = null
    try {
      const [h, p] = await Promise.all([fetchHealth(), fetchPresets()])
      capabilities.value = h.capabilities
      presets.value = p
      if (p.length > 0) {
        await selectPreset(selectedPresetId.value || p[0].dataset_id)
      }
    } catch (err) {
      errorBanner.value = err instanceof Error ? err.message : String(err)
    } finally {
      busy.value = false
    }
  }

  async function selectPreset(presetId: string): Promise<void> {
    busy.value = true
    errorBanner.value = null
    selectedPresetId.value = presetId
    try {
      const summary = await loadPresetSession(presetId)
      applySessionToDraft(summary)
      await refreshGroupPreview()
    } catch (err) {
      errorBanner.value = err instanceof Error ? err.message : String(err)
    } finally {
      busy.value = false
    }
  }

  async function uploadFiles(
    files: File[],
    opts: { joinMode?: string; joinOn?: string; timeCol?: string; toleranceSec?: number } = {},
  ): Promise<void> {
    busy.value = true
    errorBanner.value = null
    try {
      const summary = await uploadDatasetFiles(files, opts)
      applySessionToDraft(summary)
      await refreshGroupPreview()
    } catch (err) {
      errorBanner.value = err instanceof Error ? err.message : String(err)
    } finally {
      busy.value = false
    }
  }

  async function refreshGroupPreview(): Promise<void> {
    if (!session.value) return
    try {
      groupPreview.value = await fetchGroupPreview({
        sessionId: session.value.session_id,
        targetColumn: draft.target_columns[0] ?? null,
        holdoutColumn: draft.holdout_groups_column,
        batchColumn: draft.batch_groups_column,
      })
    } catch {
      groupPreview.value = { has_batch_groups: false, target_icc: 0, holdout_purity: 0, danger: false }
    }
  }

  async function executeCalibrationAndAudit(jumpToStep = 2): Promise<void> {
    if (!session.value) return
    busy.value = true
    errorBanner.value = null
    try {
      const rep = await runStudyAudit({
        session_id: session.value.session_id,
        study_name: draft.study_name,
        mode: draft.mode,
        observers: draft.observers,
        target_columns: draft.target_columns,
        holdout_groups_column: draft.holdout_groups_column,
        batch_groups_column: draft.batch_groups_column,
        env_groups_column: draft.env_groups_column,
        baseline_prior_column: draft.baseline_prior_column,
        timestamps_column: draft.timestamps_column,
        backend: draft.backend,
        nan_policy: draft.nan_policy,
        k_shared: draft.k_shared,
        allow_joint: draft.allow_joint,
        allow_harmonic: draft.allow_harmonic,
        allow_student_t: draft.allow_student_t,
        cv_strategy: draft.cv_strategy,
        cv_folds: draft.cv_folds,
        test_fraction: draft.test_fraction,
        enforce_raw_data: draft.enforce_raw_data,
      })
      report.value = rep
      scoreResult.value = null
      faultControls.activeObservers = draft.observers.map((o) => o.name)
      faultControls.glitchObserver = draft.observers[0]?.name ?? null
      exportManifest.value = await requestExport(session.value.session_id)
      activeStep.value = jumpToStep
    } catch (err) {
      errorBanner.value = err instanceof Error ? err.message : String(err)
    } finally {
      busy.value = false
    }
  }

  async function runScoreNew(params: {
    files: File[]
    operation: 'predict' | 'translate' | 'denoise'
    targetObserver?: string | null
    activeObservers?: string[]
    soloGlasses?: boolean
  }): Promise<void> {
    if (!session.value) return
    busy.value = true
    errorBanner.value = null
    try {
      scoreResult.value = await scoreNewDataset({
        sessionId: session.value.session_id,
        ...params,
      })
      exportManifest.value = await requestExport(session.value.session_id)
    } catch (err) {
      errorBanner.value = err instanceof Error ? err.message : String(err)
    } finally {
      busy.value = false
    }
  }

  async function runScoreHoldout(params: {
    operation: 'predict' | 'translate' | 'denoise'
    targetObserver?: string | null
    activeObservers?: string[]
    soloGlasses?: boolean
  }): Promise<void> {
    if (!session.value) return
    busy.value = true
    errorBanner.value = null
    try {
      scoreResult.value = await scoreHoldoutDataset({
        sessionId: session.value.session_id,
        ...params,
      })
      exportManifest.value = await requestExport(session.value.session_id)
    } catch (err) {
      errorBanner.value = err instanceof Error ? err.message : String(err)
    } finally {
      busy.value = false
    }
  }

  async function runFaultSimulation(): Promise<void> {
    if (!session.value || !report.value) return
    busy.value = true
    errorBanner.value = null
    try {
      faultResult.value = await simulateFaultScenario({
        session_id: session.value.session_id,
        active_observers: faultControls.activeObservers,
        glitch_observer: faultControls.glitchObserver,
        glitch_sigma: faultControls.glitchSigma,
        regime_shift_sigma: faultControls.regimeShiftSigma,
      })
    } catch (err) {
      errorBanner.value = err instanceof Error ? err.message : String(err)
    } finally {
      busy.value = false
    }
  }

  async function runDoIntervention(interventions: Record<string, number>): Promise<void> {
    if (!session.value) return
    busy.value = true
    errorBanner.value = null
    try {
      interventionResult.value = await queryIntervention({
        session_id: session.value.session_id,
        interventions,
      })
    } catch (err) {
      errorBanner.value = err instanceof Error ? err.message : String(err)
    } finally {
      busy.value = false
    }
  }

  async function saveArtifactsToDisk(targetDir: string): Promise<void> {
    if (!session.value) return
    busy.value = true
    errorBanner.value = null
    try {
      exportManifest.value = await requestExport(session.value.session_id, targetDir)
    } catch (err) {
      errorBanner.value = err instanceof Error ? err.message : String(err)
    } finally {
      busy.value = false
    }
  }

  return {
    darkMode,
    activeStep,
    busy,
    errorBanner,
    capabilities,
    presets,
    selectedPresetId,
    session,
    report,
    exportManifest,
    scoreResult,
    faultResult,
    interventionResult,
    groupPreview,
    draft,
    faultControls,
    initialize,
    selectPreset,
    uploadFiles,
    refreshGroupPreview,
    executeCalibrationAndAudit,
    runScoreNew,
    runScoreHoldout,
    runFaultSimulation,
    runDoIntervention,
    saveArtifactsToDisk,
  }
}
