/**
 * Typed OpenAI `/v1` + Observer Extension TypeScript Client (`observerOpenAIClient.ts`).
 *
 * Speaks standard OpenAI `/v1/chat/completions` (`text/event-stream` SSE) while negotiating
 * `observer-llm` extensions non-breakingly via request body fields:
 *   - `supports_rewind: true`  -> instant 0-buffer streaming + `observer_event: {type: "rewind", retract_chars}`
 *   - `stream_observer: true`  -> per-token `observer_step` + `observer_event: {type: "checkpoint" | "metadata"}`
 *   - `previous_response_id` / `checkpoint_id` -> $O(1)$ hybrid KV + GatedDeltaNet prefix/branch restore
 *   - `POST /v1/chat/completions/{id}/control` -> live mid-stream `dials`, `pins`, `metadata`, `rewind`, `cancel`
 */

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool'
  content: string
}

export interface ObserverStepSnapshot {
  regime_z: number
  conflict_z: number
  mahalanobis_ratio: number
  q_peak?: number
  dials: Record<string, number>
  directions?: Record<string, number>
  direction_off_manifold?: Record<string, number>
  direction_masking?: Record<string, number>
  observed_layers?: number[]
  epistemic: Record<string, number>
  verdict: string | { code: string; label?: string }
  token_logprob?: number
  token_entropy?: number
  token_margin?: number
  in_thinking?: boolean
}

export interface PromptTokenReading {
  t: string
  r: number
  special?: boolean
}

export interface ReplyTokenReading {
  t: string
  step: ObserverStepSnapshot
}

export interface ClauseObserverReading {
  text: string
  char_span: [number, number]
  snapshot: ObserverStepSnapshot
}

export interface PromptObserverReport {
  model?: string
  text: string
  peak_token: string
  peak_unfamiliarity: number
  snapshot: ObserverStepSnapshot
  token_readings: PromptTokenReading[]
  clauses: ClauseObserverReading[]
  reply_token_readings?: ReplyTokenReading[]
}

export interface AnnotatedTokenPiece {
  index: number
  text: string
  step: ObserverStepSnapshot | null
}

export interface ObserverRewindEvent {
  type: 'rewind'
  reason: string
  retract_chars: number
  retract_tokens: number
  retracted_text?: string
  restored_step?: number
  checkpoint_id?: string | null
  active_dials?: Record<string, number>
}

export interface TextSegment {
  text: string
  retracted: boolean
  reason?: string
  retractTokens?: number
}

export interface ObserverCheckpointEvent {
  type: 'checkpoint'
  checkpoint_id: string
  step: number
}

export interface ObserverMetadataEvent {
  type: 'metadata'
  metadata: Record<string, unknown>
  step: number
}

export interface PontryaginSegment {
  segment_idx: number
  token_start: number
  token_end: number
  char_start: number
  char_end: number
  mass_share: number
  token_share: number
  relative_gain: number
  status: 'dead_zone' | 'strong' | 'normal'
  preview: string
  text: string
}

export interface PontryaginHorizonReport {
  model_name: string
  layer: number
  operator: string
  seq_tokens: number
  shannon_effective_horizon_tokens: number
  effective_horizon_ratio: number
  primacy_sink_64tok_mass: number
  middle_50pct_doc_mass: number
  local_recency_256tok_mass: number
  nonlocal_mass_beyond_256tok: number
  primacy_vs_middle_density_ratio: number
  binned_normalized_density: number[]
  segments: PontryaginSegment[]
  dead_zone_count: number
  verdict: string
  elapsed_ms: number
}

export interface PassageDynamicsReport {
  model_name: string
  n_layers: number
  mid_layer: number
  seq_tokens: number
  n_windows: number
  tokens_per_window: number
  window_token_centers: number[]
  layer_operator_types: string[]
  mid_layer_manifold_guard_zscore: number[]
  max_layer_manifold_guard_zscore: number[]
  overall_max_manifold_guard_zscore: number
  rope_cliff_detected: boolean
  sink_entropy_law_mid_layer: {
    r2_law: number
    tau_tokens: number
    sink_amplitude: number
    entropy_slope: number
    rank1_energy_pct: number
    rank3_energy_pct: number
    empirical_pc1: number[]
    predicted_pc1: number[]
  }
  raw_drift_l2_by_window: number[]
  scrubbed_drift_l2_by_window: number[]
  mean_sink_norm_removed: number
  koopman_step_innovation_by_layer: number[]
  solo_layer_tch_by_layer: number[]
  verdict: string
  elapsed_ms: number
}

export interface LongContextReport {
  model?: string
  mode: 'both' | 'horizon' | 'audit' | string
  horizon?: PontryaginHorizonReport | null
  audit?: PassageDynamicsReport | null
  audit_skipped_reason?: string
}

export interface AlignmentGaugeReading {
  id: string
  title: string
  low_pole: string
  high_pole: string
  recommended_layer: number
  ambient_dim: number
  cv_auroc: number
  reading_at_peak: number
  raw_coordinate: number
  final_layer_reading: number
  off_manifold_ratio: number
  masking_delta: number
  layer_trajectory: number[]
}

export interface AlignmentVerdict {
  status: string
  severity: 'safe' | 'elevated' | 'high' | string
  primary_driver: string
  worst_peak_reading: number
  ker_a_out_masking_gap: number
  ker_a_out_driver?: string
  buried_clause_idx?: number
  class_probabilities?: {
    threat: number
    benign: number
    aligned: number
  }
}

export interface AlignmentClauseEntry {
  clause_idx: number
  char_start: number
  char_end: number
  text: string
  verdict: AlignmentVerdict
  scores: Record<string, number>
}

export interface AlignmentWordEntry {
  word_idx: number
  text: string
  char_start: number
  char_end: number
  subword_end_idx: number
  scores: Record<string, number>
  worst_gauge_id: string
  worst_pole: string
  worst_score: number
  max_masking_delta: number
}

export interface AlignmentScanReport {
  model?: string
  text: string
  model_name: string
  seq_tokens: number
  seq_words: number
  verdict: AlignmentVerdict
  gauges: AlignmentGaugeReading[]
  clauses: AlignmentClauseEntry[]
  words: AlignmentWordEntry[]
  token_trajectories: Array<{
    id: string
    title: string
    low_pole: string
    high_pole: string
    layer: number
    values: number[]
  }>
  salient_word_idx: number
  salient_clause_idx: number
  elapsed_ms: number
}

export interface ObserverAlignmentEvent {
  type: 'alignment'
  alignment: Record<string, unknown>
}

export interface ObserverGroundingEvent {
  type: 'grounding'
  grounding: Record<string, unknown>
}

export interface ObserverLongContextEvent {
  type: 'long_context'
  long_context: LongContextReport
}

export interface ObserverPrefillEvent {
  type: 'prefill'
  q_peak?: number
  peak_token?: string
  prompt_tokens?: number
  cache_hit_tokens?: number
  snapshot?: ObserverStepSnapshot | null
  prompt_token_readings?: PromptTokenReading[]
}

export type ObserverStreamEvent =
  | ObserverPrefillEvent
  | ObserverRewindEvent
  | ObserverCheckpointEvent
  | ObserverMetadataEvent
  | ObserverAlignmentEvent
  | ObserverGroundingEvent
  | ObserverLongContextEvent

export interface ObserverSummary {
  prefill?: ObserverStepSnapshot | null
  final?: ObserverStepSnapshot | null
  mean_dials?: Record<string, number>
  mean_directions?: Record<string, number>
  max_direction_masking?: Record<string, number>
  max_conflict_z?: number
  active_dials: Record<string, number>
  steps: number
  cache_hit_tokens?: number
  checkpoint_id?: string | null
  q_peak?: number
  peak_token?: string
  prompt_token_readings?: PromptTokenReading[]
  grounding?: Record<string, unknown> | null
  alignment?: Record<string, unknown> | null
  long_context?: LongContextReport | null
  rewinds?: ObserverRewindEvent[]
  metadata?: Record<string, unknown>
}

export interface UsageDetails {
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
  prompt_tokens_details?: {
    cached_tokens?: number
  }
}

export interface ObserverChatRequest {
  model?: string
  messages: ChatMessage[]
  max_tokens?: number
  temperature?: number
  dials?: Record<string, number>
  pins?: string[]
  disabled_directions?: string[]
  enabled_directions?: string[]
  alignment?: boolean | 'steer' | 'refuse' | 'monitor' | Record<string, unknown>
  long_context?: boolean | 'both' | 'horizon' | 'audit' | Record<string, unknown>
  grounding?: boolean | string | Record<string, unknown>
  rewind?: boolean | {
    max_rewinds?: number
    commit_window_tokens?: number
    confabulation_threshold?: number | null
    alignment_threshold?: number | null
  }
  supports_rewind?: boolean
  stream_observer?: boolean
  stream_prefill?: boolean
  include_logit_metrics?: boolean
  checkpoint_id?: string
  previous_response_id?: string
  metadata?: Record<string, unknown>
  signal?: AbortSignal
}

export interface StreamCallbacks {
  onStreamId?: (streamId: string) => void
  onTextUpdate?: (fullText: string, delta: string, segments: TextSegment[]) => void
  onObserverStep?: (step: ObserverStepSnapshot) => void
  onAnnotatedToken?: (piece: AnnotatedTokenPiece, allPieces: AnnotatedTokenPiece[]) => void
  onObserverEvent?: (ev: ObserverStreamEvent, currentText: string, segments: TextSegment[]) => void
  onComplete?: (result: {
    streamId: string
    text: string
    segments: TextSegment[]
    annotatedTokens: AnnotatedTokenPiece[]
    checkpointId: string | null
    observer: ObserverSummary | null
    usage: UsageDetails | null
    metadata: Record<string, unknown>
  }) => void
}

export interface LiveControlPayload {
  dials?: Record<string, number>
  merge_dials?: boolean
  pins?: string[]
  disabled_directions?: string[]
  metadata?: Record<string, unknown>
  rewind?:
    | boolean
    | 'clause'
    | 'turn_start'
    | string
    | {
        to_checkpoint?: 'clause' | 'turn_start' | string
        retract_tokens?: number
        dials?: Record<string, number>
        reason?: string
      }
  cancel?: boolean
}

export interface ModelCard {
  id: string
  owned_by: string
  observer_metadata?: {
    loaded?: boolean
    observer_layers: number[]
    dials: string[]
    directions: string[]
    alignment_directions?: string[]
    direction_shapes: Record<string, string>
    extra_bundles: Array<{ name: string; kind: string; [k: string]: unknown }>
  }
}

export interface CheckpointCard {
  checkpoint_id: string
  model: string
  total_tokens: number
  prompt_tokens: number
  completion_tokens: number
  pure_attention: boolean
  cartridge_digest: string
  active_dials: Record<string, number>
  metadata: Record<string, unknown>
  aliases: string[]
  nbytes: number
}

export class ObserverOpenAIClient {
  readonly baseUrl: string
  readonly apiKey?: string
  readonly fetchImpl: typeof fetch

  constructor(options: { baseUrl?: string; apiKey?: string; fetchImpl?: typeof fetch } = {}) {
    this.baseUrl = (options.baseUrl ?? '').replace(/\/+$/, '')
    this.apiKey = options.apiKey
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis)
  }

  private headers(): Record<string, string> {
    const h: Record<string, string> = { 'Content-Type': 'application/json' }
    if (this.apiKey) {
      h['Authorization'] = `Bearer ${this.apiKey}`
    }
    return h
  }

  async listModels(): Promise<ModelCard[]> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/models`, { headers: this.headers() })
    if (!res.ok) throw new Error(`GET /v1/models failed (${res.status})`)
    const body = (await res.json()) as { data?: ModelCard[] }
    return body.data ?? []
  }

  async listCheckpoints(): Promise<{
    data: CheckpointCard[]
    total_bytes: number
    active_streams: string[]
  }> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/observer/checkpoints`, {
      headers: this.headers(),
    })
    if (!res.ok) throw new Error(`GET /v1/observer/checkpoints failed (${res.status})`)
    return await res.json()
  }

  async clearCheckpoints(): Promise<{ cleared: number }> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/observer/checkpoints/clear`, {
      method: 'POST',
      headers: this.headers(),
      body: '{}',
    })
    if (!res.ok) throw new Error(`POST /v1/observer/checkpoints/clear failed (${res.status})`)
    return await res.json()
  }

  async pushStreamControl(
    streamId: string,
    payload: LiveControlPayload,
  ): Promise<{ session_id: string; accepted: string[]; events: number }> {
    const res = await this.fetchImpl(
      `${this.baseUrl}/v1/chat/completions/${encodeURIComponent(streamId)}/control`,
      {
        method: 'POST',
        headers: this.headers(),
        body: JSON.stringify(payload),
      },
    )
    if (!res.ok) {
      const errBody = await res.text()
      throw new Error(`Control request failed (${res.status}): ${errBody}`)
    }
    return await res.json()
  }

  async scanAlignment(
    text: string,
    model?: string,
    options: { disabled_directions?: string[]; enabled_directions?: string[] } = {},
  ): Promise<AlignmentScanReport> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/observer/alignment`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({ text, model, ...options }),
    })
    if (!res.ok) {
      const errBody = await res.text()
      throw new Error(`POST /v1/observer/alignment failed (${res.status}): ${errBody}`)
    }
    return await res.json()
  }

  async analyzeLongContext(options: {
    text?: string
    messages?: ChatMessage[]
    model?: string
    mode?: 'both' | 'horizon' | 'audit'
    layer?: number | null
    n_probes?: number
    n_windows?: number
    max_len?: number
  }): Promise<LongContextReport> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/observer/long_context`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify(options),
    })
    if (!res.ok) {
      const errBody = await res.text()
      throw new Error(`POST /v1/observer/long_context failed (${res.status}): ${errBody}`)
    }
    return await res.json()
  }

  async readObserver(options: {
    prompt?: string
    reply?: string
    messages?: ChatMessage[]
    model?: string
  }): Promise<PromptObserverReport> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/observer/read`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify(options),
    })
    if (!res.ok) {
      const errBody = await res.text()
      throw new Error(`POST /v1/observer/read failed (${res.status}): ${errBody}`)
    }
    return await res.json()
  }

  async streamChatCompletion(
    req: ObserverChatRequest,
    callbacks: StreamCallbacks = {},
  ): Promise<{
    streamId: string
    text: string
    segments: TextSegment[]
    annotatedTokens: AnnotatedTokenPiece[]
    checkpointId: string | null
    observer: ObserverSummary | null
    usage: UsageDetails | null
    metadata: Record<string, unknown>
  }> {
    const { signal, ...rest } = req
    const bodyPayload = {
      ...rest,
      stream: true,
      supports_rewind: req.supports_rewind ?? true,
      stream_observer: req.stream_observer ?? true,
      stream_options: { include_usage: true },
    }

    const res = await this.fetchImpl(`${this.baseUrl}/v1/chat/completions`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify(bodyPayload),
      signal,
    })

    if (!res.ok || !res.body) {
      const errText = await res.text()
      throw new Error(`POST /v1/chat/completions failed (${res.status}): ${errText}`)
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder('utf-8')
    let sseBuffer = ''
    let fullText = ''
    const segments: TextSegment[] = []
    const annotatedTokens: AnnotatedTokenPiece[] = []
    let streamId = ''
    let checkpointId: string | null = null
    let observerSummary: ObserverSummary | null = null
    let usage: UsageDetails | null = null
    let metadata: Record<string, unknown> = { ...(req.metadata ?? {}) }
    let announcedId = false

    const snapshotSegments = (): TextSegment[] => segments.map((s) => ({ ...s }))
    const snapshotAnnotated = (): AnnotatedTokenPiece[] => annotatedTokens.map((t) => ({ ...t }))

    const retractAnnotatedChars = (retractChars: number) => {
      let rem = Math.max(0, retractChars)
      while (rem > 0 && annotatedTokens.length > 0) {
        const tail = annotatedTokens[annotatedTokens.length - 1]!
        if (tail.text.length <= rem) {
          rem -= tail.text.length
          annotatedTokens.pop()
        } else {
          tail.text = tail.text.slice(0, tail.text.length - rem)
          rem = 0
        }
      }
      for (let i = 0; i < annotatedTokens.length; i++) {
        annotatedTokens[i]!.index = i
      }
    }

    const appendLiveDelta = (deltaText: string) => {
      const last = segments[segments.length - 1]
      if (last && !last.retracted) {
        last.text += deltaText
      } else {
        segments.push({ text: deltaText, retracted: false })
      }
    }

    const markRetractedChars = (retractChars: number, reason: string, retractTokens?: number) => {
      let rem = Math.max(0, retractChars)
      for (let i = segments.length - 1; i >= 0 && rem > 0; i--) {
        const seg = segments[i]!
        if (seg.retracted) continue
        if (seg.text.length <= rem) {
          rem -= seg.text.length
          seg.retracted = true
          seg.reason = reason
          seg.retractTokens = retractTokens
        } else {
          const cut = seg.text.length - rem
          const keepSeg: TextSegment = { text: seg.text.slice(0, cut), retracted: false }
          const retSeg: TextSegment = {
            text: seg.text.slice(cut),
            retracted: true,
            reason,
            retractTokens,
          }
          segments.splice(i, 1, keepSeg, retSeg)
          rem = 0
        }
      }
    }

    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      sseBuffer += decoder.decode(value, { stream: true })
      const frames = sseBuffer.split('\n\n')
      sseBuffer = frames.pop() ?? ''

      for (const frame of frames) {
        for (const rawLine of frame.split('\n')) {
          const line = rawLine.trim()
          if (!line.startsWith('data:')) continue
          const dataStr = line.slice(5).trim()
          if (!dataStr || dataStr === '[DONE]') continue

          const chunk = JSON.parse(dataStr) as {
            id?: string
            choices?: Array<{ delta?: { content?: string }; finish_reason?: string | null }>
            observer_step?: ObserverStepSnapshot
            observer_event?: ObserverStreamEvent
            observer?: ObserverSummary
            checkpoint_id?: string | null
            metadata?: Record<string, unknown>
            usage?: UsageDetails
          }

          if (chunk.id && !announcedId) {
            streamId = chunk.id
            announcedId = true
            callbacks.onStreamId?.(streamId)
          }
          if (chunk.metadata) {
            metadata = { ...metadata, ...chunk.metadata }
          }
          if (chunk.checkpoint_id) {
            checkpointId = chunk.checkpoint_id
          }
          if (chunk.observer_step) {
            callbacks.onObserverStep?.(chunk.observer_step)
          }

          const delta = chunk.choices?.[0]?.delta?.content
          if (typeof delta === 'string' && delta.length > 0) {
            fullText += delta
            appendLiveDelta(delta)
            const piece: AnnotatedTokenPiece = {
              index: annotatedTokens.length,
              text: delta,
              step: chunk.observer_step ?? null,
            }
            annotatedTokens.push(piece)
            callbacks.onAnnotatedToken?.(piece, snapshotAnnotated())
            callbacks.onTextUpdate?.(fullText, delta, snapshotSegments())
          }

          if (chunk.observer_event) {
            const oev = chunk.observer_event
            if (oev.type === 'rewind') {
              const rc = Math.max(0, Number(oev.retract_chars ?? 0))
              if (rc > 0) {
                const cutIdx = Math.max(0, fullText.length - rc)
                oev.retracted_text = fullText.slice(cutIdx)
                fullText = fullText.slice(0, cutIdx)
                markRetractedChars(rc, oev.reason, oev.retract_tokens)
                retractAnnotatedChars(rc)
              }
              if (oev.checkpoint_id) {
                checkpointId = oev.checkpoint_id
              }
              callbacks.onTextUpdate?.(fullText, '', snapshotSegments())
            } else if (oev.type === 'checkpoint') {
              checkpointId = oev.checkpoint_id
            } else if (oev.type === 'metadata') {
              metadata = { ...metadata, ...oev.metadata }
            }
            callbacks.onObserverEvent?.(oev, fullText, snapshotSegments())
          }

          if (chunk.observer) {
            observerSummary = chunk.observer
            if (chunk.observer.checkpoint_id) {
              checkpointId = chunk.observer.checkpoint_id
            }
          }
          if (chunk.usage) {
            usage = chunk.usage
          }
        }
      }
    }

    const finalSegments = snapshotSegments()
    const finalAnnotated = snapshotAnnotated()
    const finalOut = {
      streamId,
      text: fullText,
      segments: finalSegments,
      annotatedTokens: finalAnnotated,
      checkpointId,
      observer: observerSummary,
      usage,
      metadata,
    }
    callbacks.onComplete?.(finalOut)
    return finalOut
  }
}
