import type {
  EnvironmentCapabilities,
  ExportManifest,
  ObserverConfig,
  ObserverReport,
  PresetCatalogItem,
  ScoreNewResult,
  SessionSummary,
  StudyMode,
  CVStrategy,
} from '@/types/lab'

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const err = (await res.json()) as { detail?: string }
      if (err.detail) msg = err.detail
    } catch {
      msg = await res.text()
    }
    throw new Error(msg)
  }
  return (await res.json()) as T
}

export async function fetchHealth(): Promise<{ status: string; capabilities: EnvironmentCapabilities }> {
  return apiJson('/api/health')
}

export async function fetchPresets(): Promise<PresetCatalogItem[]> {
  const res = await apiJson<{ presets: PresetCatalogItem[] }>('/api/presets')
  return res.presets
}

export async function loadPresetSession(presetId: string): Promise<SessionSummary> {
  return apiJson(`/api/sessions/from-preset/${encodeURIComponent(presetId)}`, { method: 'POST' })
}

export async function uploadDatasetFiles(
  files: File[],
  opts: { joinMode?: string; joinOn?: string; timeCol?: string; toleranceSec?: number } = {},
): Promise<SessionSummary> {
  const fd = new FormData()
  for (const f of files) fd.append('files', f)
  fd.append('join_mode', opts.joinMode || 'auto')
  if (opts.joinOn) fd.append('join_on', opts.joinOn)
  if (opts.timeCol) fd.append('time_col', opts.timeCol)
  if (opts.toleranceSec !== undefined) fd.append('tolerance_sec', String(opts.toleranceSec))
  return apiJson('/api/sessions/upload', { method: 'POST', body: fd })
}

export async function fetchGroupPreview(params: {
  sessionId: string
  targetColumn?: string | null
  holdoutColumn?: string | null
  batchColumn?: string | null
}): Promise<{ has_batch_groups: boolean; target_icc: number; holdout_purity: number; danger: boolean }> {
  const qs = new URLSearchParams()
  if (params.targetColumn) qs.set('target_column', params.targetColumn)
  if (params.holdoutColumn) qs.set('holdout_groups_column', params.holdoutColumn)
  if (params.batchColumn) qs.set('batch_groups_column', params.batchColumn)
  return apiJson(`/api/sessions/${encodeURIComponent(params.sessionId)}/group-preview?${qs.toString()}`)
}

export async function runStudyAudit(payload: {
  session_id: string
  study_name: string
  mode: StudyMode
  observers: ObserverConfig[]
  target_columns: string[]
  holdout_groups_column: string | null
  batch_groups_column: string | null
  env_groups_column: string | null
  baseline_prior_column: string | null
  timestamps_column: string | null
  backend: 'auto' | 'cpu' | 'cuda'
  nan_policy: 'raise' | 'marginalize'
  k_shared: number | 'auto'
  allow_joint: 'auto' | 'force_false' | 'force_true'
  allow_harmonic: 'auto' | 'force_linear' | 'force_harmonic'
  allow_student_t: 'auto' | 'force_gaussian' | 'force_student_t'
  cv_strategy: CVStrategy
  cv_folds: number
  test_fraction: number
  enforce_raw_data: boolean
}): Promise<ObserverReport> {
  return apiJson('/api/audit', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export async function scoreNewDataset(params: {
  sessionId: string
  files: File[]
  operation: 'predict' | 'translate' | 'denoise'
  targetObserver?: string | null
  activeObservers?: string[]
  soloGlasses?: boolean
}): Promise<ScoreNewResult> {
  const fd = new FormData()
  fd.append('session_id', params.sessionId)
  fd.append('operation', params.operation)
  if (params.targetObserver) fd.append('target_observer', params.targetObserver)
  if (params.activeObservers && params.activeObservers.length > 0) {
    fd.append('active_observers', params.activeObservers.join(','))
  }
  fd.append('solo_glasses', String(params.soloGlasses ?? true))
  for (const f of params.files) fd.append('files', f)
  return apiJson('/api/score-new', { method: 'POST', body: fd })
}

export async function scoreHoldoutDataset(params: {
  sessionId: string
  operation: 'predict' | 'translate' | 'denoise'
  targetObserver?: string | null
  activeObservers?: string[]
  soloGlasses?: boolean
}): Promise<ScoreNewResult> {
  return apiJson('/api/score-holdout', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: params.sessionId,
      operation: params.operation,
      target_observer: params.targetObserver || null,
      active_observers: params.activeObservers && params.activeObservers.length > 0 ? params.activeObservers : null,
      solo_glasses: params.soloGlasses ?? true,
    }),
  })
}

export function getHoldoutCsvUrl(sessionId: string): string {
  return `/api/sessions/${encodeURIComponent(sessionId)}/holdout.csv`
}

export async function simulateFaultScenario(payload: {
  session_id: string
  active_observers: string[]
  glitch_observer: string | null
  glitch_sigma: number
  regime_shift_sigma: number
  max_points?: number
}): Promise<{ summary: Record<string, number>; series: Record<string, unknown>[] }> {
  return apiJson('/api/simulate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export async function queryIntervention(payload: {
  session_id: string
  interventions: Record<string, number>
}): Promise<{ do: Record<string, any>; conditional: Record<string, any> }> {
  return apiJson('/api/intervene', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export async function requestExport(sessionId: string, outputDir?: string): Promise<ExportManifest> {
  return apiJson('/api/export', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, output_dir: outputDir || null }),
  })
}

export function getBundleZipUrl(sessionId: string): string {
  return `/api/sessions/${encodeURIComponent(sessionId)}/bundle.zip`
}

export function getTypstReportUrl(sessionId: string): string {
  return `/api/sessions/${encodeURIComponent(sessionId)}/report.typ`
}
