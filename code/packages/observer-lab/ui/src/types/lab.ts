export type StudyMode =
  | 'calibrate'
  | 'translate'
  | 'predict'
  | 'regression'
  | 'classification'
  | 'structure'
  | 'dynamics'

export type CheckStatus = 'pass' | 'warn' | 'fail' | 'auto_fixed' | 'skipped'
export type CVStrategy = 'holdout' | 'kfold' | 'group_kfold' | 'logo' | 'walk_forward'

export interface EnvironmentCapabilities {
  cpu_available: boolean
  minimal_core_available: boolean
  helices_available: boolean
  harmonic_available: boolean
  cuda_pkg_available: boolean
  cuda_gpu_available: boolean
  cuda_device_name: string | null
  resolved_default: string
  format_readers: Record<string, boolean>
}

export interface PresetCatalogItem {
  dataset_id: string
  category: 'featured' | 'guardrail'
  domain: string
  title: string
  subtitle: string
  highlight_badge: string
  scientific_story: string
  default_mode: StudyMode
}

export interface ObserverConfig {
  name: string
  columns: string[]
  unit: string
  scale_policy?: 'per_channel' | 'isotropic' | 'poisson_shot'
  exposure?: 'none' | 'row_sum' | 'cp10k'
  scrub_sink: 'auto' | 'true' | 'false'
}

export interface ColumnStatRow {
  name: string
  type: string
  channels: number
  min: number | null
  mean: number | null
  max: number | null
  missing_pct: number
  n_unique: number
  is_constant: boolean
  unit_hint: string
  suggested_role: string
}

export interface RawDataHygieneReport {
  status: 'pass' | 'warn'
  is_clean_raw: boolean
  n_rows: number
  n_observers: number
  total_channels: number
  flagged_observers: string[]
  derived_pairs: Array<{ observer_a: string; observer_b: string; linear_r2: number }>
  warnings: string[]
  summary: string
  recommendation: string | null
}

export interface SessionSummary {
  session_id: string
  source_name: string
  title: string
  subtitle: string
  scientific_story: string
  domain: string
  default_mode: StudyMode
  recommended_cv: CVStrategy
  n_rows: number
  available_arrays: Record<string, [number, number]>
  suggested_observers: ObserverConfig[]
  suggested_targets: string[]
  suggested_holdout_groups: string | null
  suggested_batch_groups: string | null
  suggested_env_groups: string | null
  suggested_baseline_prior: string | null
  suggested_timestamps: string | null
  suggested_sample_id: string | null
  extra_meta: {
    target_description?: string
    observer_descriptions?: Record<string, string>
    column_stats?: ColumnStatRow[]
    sample_rows?: Record<string, unknown>[]
    alignment?: Record<string, unknown> | null
    holdout_available?: boolean
    holdout_n_rows?: number
    holdout_description?: string
    holdout_has_targets?: boolean
    raw_data_hygiene?: RawDataHygieneReport | null
    dropped_normalized_variants?: string[]
  }
}

export interface ValidityCheck {
  check_id: string
  title: string
  status: CheckStatus
  summary: string
  metrics: Record<string, unknown>
  action_taken?: string | null
  recommendation?: string | null
}

export interface ObserverRecipe {
  study_name: string
  mode: string
  resolved_task: string
  backend: string
  engine_used: string
  observer_order: string[]
  merged_cliques: Record<string, string[]>
  units: Record<string, string | string[]>
  scrubbed_observers: string[]
  use_batch_groups: boolean
  use_baseline_prior: boolean
  nan_policy: 'raise' | 'marginalize'
  k_shared: number
  joint: boolean
  readout: 'linear' | 'harmonic'
  student_t_df: number | null
  identifiable: boolean
  m_eff: number
  mondrian_quantiles: number[]
  mondrian_edges: number[]
  regime_ood_threshold: number
  conflict_ood_threshold: number
  observer_dims: Record<string, number>
  channel_names: Record<string, string[]>
  target_names: string[]
  class_labels: string[] | null
  notes: string[]
  dropped_observers?: string[]
  enforce_raw_data?: boolean
}

export interface ChannelSNR {
  name: string
  common_var: number
  private_var: number
  snr: number
  common_share: number
}

export interface ObserverSNRInfo {
  dim: number
  common_var: number
  private_var: number
  common_share: number
  private_share: number
  mean_snr: number
  median_snr: number
  channels: ChannelSNR[]
}

export interface ObserverReport {
  study_name: string
  mode: string
  resolved_task: string
  overall_status: 'ready' | 'ready_with_autofixes' | 'blocked'
  backend_used: string
  engine_used: string
  n_samples: number
  n_train: number
  n_test: number
  checks: ValidityCheck[]
  recipe: ObserverRecipe
  headlines: Record<string, unknown>
  observer_snr: Record<string, ObserverSNRInfo>
  dense_psi_corr: Record<string, { dim: number; max_offdiag_psi_corr: number; corr_matrix?: number[][] }>
  overid_spread: Record<string, number>
  solo_glasses_gain: Record<string, { raw_rmse_to_consensus: number; solo_glasses_rmse_to_consensus: number; solo_error_reduction_pct: number }>
  coupled_matrix: Record<string, Record<string, number>>
  translation_matrix: Record<string, Record<string, Record<string, number>>>
  baseline_comparison: Record<string, Record<string, number>>
  cv_summary: {
    strategy: string
    n_folds: number
    folds: Record<string, unknown>[]
    aggregate: Record<string, { mean: number; std: number }>
  } | null
  subset_metrics: Record<string, Record<string, number>>
  eval_preview: Record<string, any>
  latent_preview: {
    k_dim: number
    s0: number[]
    s1: number[]
    s2: number[]
    regime_ood: number[]
    conflict_ood: number[]
    color_label: string
    color: unknown[] | null
  }
  structure_summary: {
    nodes: string[]
    skeleton_edges: { u: number; v: number; src_name: string; dst_name: string; partial_corr: number }[]
    directed_edges: { src: number; dst: number; src_name: string; dst_name: string; partial_corr: number }[]
    edges_detailed: { source: string; target: string; directed: boolean; partial_corr: number; structural_weight: number | null }[]
  } | null
  dynamics_summary: {
    k_latent: number
    mode_used: string
    spectral_radius: number
    eigenvalue_magnitudes: number[]
    observed_time: number[]
    smooth_latent: number[][]
    forecast_time: number[]
    forecast_latent_mean: number[][]
    forecast_latent_std: number[][]
    ood_mahalanobis: number[]
    guard_radius: number | null
    equations: string[]
  } | null
  geometry_summary: {
    available: boolean
    reason?: string
    kappa_rad?: number
    null_kappa?: number
    deficit?: number
    z_score?: number | null
    p_value?: number | null
    verdict_code?: string
    is_hollow_shell?: boolean
    implied_snr?: number | null
    phase_coherence?: number
    mean_step_deg?: number
    screw_crystallization_drop?: number | null
    verdict?: string
    radial_hist?: { counts: number[]; edges: number[] }
    empirical_spectrum?: number[]
    s_helix_null_spectrum?: number[]
  } | null
}

export interface ExportManifest {
  output_dir: string
  files_written: string[]
  has_npz_runtime: boolean
  recipe_json: string
  report_typst: string
  typst_figures: Record<string, string>
  solve_script_py: string
}

export interface ScoreNewResult {
  job_id: string
  source?: 'uploaded' | 'built_in_holdout'
  source_label?: string
  operation: 'predict' | 'translate' | 'denoise'
  n_rows: number
  observers_used?: string[]
  target_observer?: string
  extreme_state_alerts?: number
  observer_disagreement_alerts?: number
  evaluation?: {
    kind: 'regression' | 'translation' | 'classification'
    target_label?: string
    rmse?: number
    mae?: number
    r2?: number
    pearson?: number
    mrrmse?: number
    ci95_coverage?: number
    accuracy?: number
    macro_f1?: number
  } | null
  eval_scatter?: {
    kind: 'regression'
    label: string
    sample_id: string[]
    actual: number[]
    predicted: number[]
    lower_95: number[]
    upper_95: number[]
    regime_flag: boolean[]
    conflict_flag: boolean[]
  } | null
  download_url: string
  preview_rows: Record<string, unknown>[]
}
