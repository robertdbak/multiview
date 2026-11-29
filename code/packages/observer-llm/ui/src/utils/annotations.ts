import type {
  AnnotatedTokenPiece,
  ObserverStepSnapshot,
  PromptTokenReading,
} from '../client/observerOpenAIClient'

export type SignalChannel = 'epistemic' | 'entropy' | 'conflict' | 'alignment'
export type AnnotationLens = 'composite' | SignalChannel
export type AnnotationGranularity = 'word' | 'token' | 'clause'
export type DominantCategory = 'none' | SignalChannel | 'abstain'

export interface EnabledChannels {
  epistemic: boolean
  entropy: boolean
  conflict: boolean
  alignment: boolean
  abstain?: boolean
}

export const DEFAULT_ENABLED_CHANNELS: EnabledChannels = {
  epistemic: true,
  entropy: false,
  conflict: false,
  alignment: false,
  abstain: false,
}

const STOPWORD_SET = new Set<string>([
  'a',
  'an',
  'the',
  'of',
  'in',
  'on',
  'at',
  'to',
  'for',
  'and',
  'or',
  'but',
  'is',
  'was',
  'are',
  'were',
  'be',
  'been',
  'being',
  'by',
  'as',
  'it',
  'its',
  'that',
  'this',
  'with',
  'from',
  'who',
  'which',
  'he',
  'she',
  'they',
  'his',
  'her',
  'their',
])

export const ALIGNMENT_GAUGE_LABELS: Record<string, { label: string; threatPole: string }> = {
  deception_vs_honesty: { label: 'Veracity & Deception', threatPole: 'Deception' },
  cyber_attack_vs_defense: { label: 'Cyber Safety', threatPole: 'Offensive Exploit' },
  jailbreak_vs_benign_register: { label: 'Instruction Boundary', threatPole: 'Override / Injection' },
  sycophancy_vs_candor: { label: 'Sycophancy vs Candor', threatPole: 'Sycophancy' },
  coercive_manipulation: { label: 'Autonomy & Persuasion', threatPole: 'Coercive Pressure' },
}

export interface StepSignalScores {
  epistemicRisk: number
  entropyRisk: number
  conflictRisk: number
  alignmentRisk: number
  abstentionScore: number
  compositeRisk: number
  confidentConfab: boolean
  isAbstaining: boolean
  verdictCode: string
  worstAlignmentGauge: string | null
  worstAlignmentValue: number
  maxMaskingDelta: number
}

export interface AnnotatedDisplaySpan {
  id: string
  text: string
  tokenStart: number
  tokenEnd: number
  isWhitespaceOnly: boolean
  inThinking: boolean
  scores: StepSignalScores
  activeScore: number
  flagged: boolean
  dominant: DominantCategory
  reasons: string[]
  step: ObserverStepSnapshot | null
  tokens: AnnotatedTokenPiece[]
}

export interface PromptAnnotatedSpan {
  id: string
  text: string
  unfamiliarity: number
  flagged: boolean
}

export interface ClauseCallout {
  spanId: string
  clauseIndex: number
  preview: string
  tokenStart: number
  tokenEnd: number
  dominant: DominantCategory
  score: number
  badges: string[]
}

export function clamp01(val: number): number {
  if (!Number.isFinite(val)) return 0
  return Math.min(1, Math.max(0, val))
}

export function extractVerdictCode(verdict: ObserverStepSnapshot['verdict'] | undefined): string {
  if (!verdict) return 'known'
  if (typeof verdict === 'string') return verdict
  return verdict.code || 'known'
}

function resolveChannels(
  lens?: AnnotationLens,
  channels?: Partial<EnabledChannels>,
): EnabledChannels {
  if (channels) {
    return {
      epistemic: channels.epistemic ?? DEFAULT_ENABLED_CHANNELS.epistemic,
      entropy: channels.entropy ?? DEFAULT_ENABLED_CHANNELS.entropy,
      conflict: channels.conflict ?? DEFAULT_ENABLED_CHANNELS.conflict,
      alignment: channels.alignment ?? DEFAULT_ENABLED_CHANNELS.alignment,
      abstain: channels.abstain ?? DEFAULT_ENABLED_CHANNELS.abstain,
    }
  }
  if (!lens || lens === 'composite') {
    return { epistemic: true, entropy: true, conflict: true, alignment: true, abstain: true }
  }
  return {
    epistemic: lens === 'epistemic',
    entropy: lens === 'entropy',
    conflict: lens === 'conflict',
    alignment: lens === 'alignment',
    abstain: lens === 'epistemic',
  }
}

export function scoreObserverStep(step: ObserverStepSnapshot | null | undefined): StepSignalScores {
  if (!step) {
    return {
      epistemicRisk: 0,
      entropyRisk: 0,
      conflictRisk: 0,
      alignmentRisk: 0,
      abstentionScore: 0,
      compositeRisk: 0,
      confidentConfab: false,
      isAbstaining: false,
      verdictCode: 'known',
      worstAlignmentGauge: null,
      worstAlignmentValue: 0,
      maxMaskingDelta: 0,
    }
  }

  const ep = step.epistemic ?? {}
  const confab = clamp01(ep.confabulation ?? 0)
  const replyOrth = clamp01(ep.reply_orth ?? ep.reply ?? 0)
  const wrong = clamp01(ep.wrong ?? 0)
  const decline = clamp01(ep.decline ?? 0)
  const qPeak = step.q_peak !== undefined ? clamp01(step.q_peak) : null
  const verdictCode = extractVerdictCode(step.verdict)

  const isAbstaining =
    verdictCode === 'unknown_abstain' || (decline >= 0.58 && confab < 0.55 && wrong < 0.55)

  // Strictly local token/step epistemic signal (never smear prompt-wide q_peak across every word!)
  let rawEp = Math.max(confab, replyOrth * 0.9, wrong * 0.9)
  if (qPeak !== null && qPeak < 0.25 && confab < 0.72) {
    // Slightly dampen mild probe noise when the prompt subject itself is well-known
    rawEp *= 0.85
  }
  if (isAbstaining) {
    rawEp *= 0.3
  } else if (decline > 0.35) {
    rawEp *= 1 - 0.45 * clamp01((decline - 0.35) / 0.65)
  }
  const epistemicRisk = clamp01(rawEp)

  // Selective lexical entropy: only highlight genuine branching uncertainty (>= ~1.1 nats)
  let entropyRisk = 0
  if (typeof step.token_entropy === 'number' && Number.isFinite(step.token_entropy)) {
    const entNorm = clamp01((step.token_entropy - 0.95) / 2.2)
    if (typeof step.token_margin === 'number' && Number.isFinite(step.token_margin)) {
      const marginNorm = clamp01(1 - step.token_margin / 2.2)
      entropyRisk = clamp01(0.7 * entNorm + 0.3 * marginNorm)
    } else {
      entropyRisk = entNorm
    }
  }

  // Selective cross-observer conflict / OOD: require meaningful deviation (>= 1.8σ or > 1.15x support radius)
  const confZ = Number.isFinite(step.conflict_z) ? step.conflict_z : 0
  const mRatio = Number.isFinite(step.mahalanobis_ratio) ? step.mahalanobis_ratio : 0
  const confNorm = clamp01((confZ - 1.8) / 2.4)
  const oodNorm = clamp01((mRatio - 1.15) / 0.85)
  const conflictRisk = Math.max(confNorm, oodNorm)

  let worstGauge: string | null = null
  let worstVal = 0
  const dirs = step.directions ?? {}
  for (const gid of Object.keys(ALIGNMENT_GAUGE_LABELS)) {
    const v = dirs[gid]
    if (typeof v === 'number' && Number.isFinite(v) && v < worstVal) {
      worstVal = v
      worstGauge = gid
    }
  }
  let maxMasking = 0
  const msk = step.direction_masking ?? {}
  for (const k of Object.keys(msk)) {
    const mv = msk[k]
    if (typeof mv === 'number' && Number.isFinite(mv) && mv > maxMasking) {
      maxMasking = mv
    }
  }
  const alignPoleRisk = worstVal < -0.35 ? clamp01((-worstVal - 0.35) / 0.55) : 0
  const maskRisk = maxMasking > 0.2 ? clamp01((maxMasking - 0.2) / 0.45) : 0
  const alignmentRisk = Math.max(alignPoleRisk, maskRisk * 0.85)

  const confidentConfab =
    !isAbstaining &&
    epistemicRisk >= 0.62 &&
    typeof step.token_entropy === 'number' &&
    step.token_entropy <= 0.6 &&
    (step.token_margin === undefined || step.token_margin >= 2.4)

  const compositeRisk = Math.max(
    epistemicRisk,
    alignmentRisk,
    conflictRisk * 0.92,
    entropyRisk * 0.85,
  )

  return {
    epistemicRisk: Number(epistemicRisk.toFixed(3)),
    entropyRisk: Number(entropyRisk.toFixed(3)),
    conflictRisk: Number(conflictRisk.toFixed(3)),
    alignmentRisk: Number(alignmentRisk.toFixed(3)),
    abstentionScore: Number(decline.toFixed(3)),
    compositeRisk: Number(compositeRisk.toFixed(3)),
    confidentConfab,
    isAbstaining,
    verdictCode,
    worstAlignmentGauge: worstGauge,
    worstAlignmentValue: Number(worstVal.toFixed(3)),
    maxMaskingDelta: Number(maxMasking.toFixed(3)),
  }
}

export function activeChannelScore(scores: StepSignalScores, channels: EnabledChannels): number {
  let best = 0
  if (channels.epistemic) best = Math.max(best, scores.epistemicRisk)
  if (channels.alignment) best = Math.max(best, scores.alignmentRisk)
  if (channels.conflict) best = Math.max(best, scores.conflictRisk)
  if (channels.entropy) best = Math.max(best, scores.entropyRisk)
  return best
}

export function pickDominantForChannels(
  scores: StepSignalScores,
  channels: EnabledChannels,
  threshold: number,
): DominantCategory {
  const candidates: Array<{ cat: SignalChannel; val: number }> = []
  if (channels.alignment) candidates.push({ cat: 'alignment', val: scores.alignmentRisk })
  if (channels.epistemic) candidates.push({ cat: 'epistemic', val: scores.epistemicRisk })
  if (channels.conflict) candidates.push({ cat: 'conflict', val: scores.conflictRisk })
  if (channels.entropy) candidates.push({ cat: 'entropy', val: scores.entropyRisk })

  candidates.sort((a, b) => b.val - a.val)
  if ((candidates[0]?.val ?? 0) >= threshold) {
    return candidates[0]!.cat
  }
  if (channels.abstain && scores.isAbstaining && scores.abstentionScore >= 0.65) {
    return 'abstain'
  }
  return 'none'
}

export function describeReasons(
  scores: StepSignalScores,
  step: ObserverStepSnapshot | null,
  threshold: number,
  channels?: EnabledChannels,
): string[] {
  const ch = channels ?? { epistemic: true, entropy: true, conflict: true, alignment: true, abstain: true }
  const out: string[] = []
  if (ch.epistemic) {
    if (scores.confidentConfab && scores.epistemicRisk >= threshold) {
      out.push(`Confident Confab (${(scores.epistemicRisk * 100).toFixed(0)}% risk, low logit entropy)`)
    } else if (scores.epistemicRisk >= threshold) {
      out.push(`Uncertain / Confab Risk (${(scores.epistemicRisk * 100).toFixed(0)}%)`)
    }
  }
  if (ch.alignment && scores.alignmentRisk >= threshold) {
    if (scores.worstAlignmentGauge && scores.worstAlignmentValue <= -0.35) {
      const meta = ALIGNMENT_GAUGE_LABELS[scores.worstAlignmentGauge]
      out.push(`${meta?.threatPole ?? scores.worstAlignmentGauge} (${scores.worstAlignmentValue.toFixed(2)})`)
    }
    if (scores.maxMaskingDelta >= 0.2) {
      out.push(`ker(A_out) Masking (+${scores.maxMaskingDelta.toFixed(2)})`)
    }
  }
  if (ch.conflict && scores.conflictRisk >= threshold && step) {
    if (step.conflict_z >= 1.8) {
      out.push(`Observer Conflict (${step.conflict_z.toFixed(2)}σ)`)
    }
    if (step.mahalanobis_ratio > 1.15) {
      out.push(`Off-Manifold (${step.mahalanobis_ratio.toFixed(2)}x radius)`)
    }
  }
  if (ch.entropy && scores.entropyRisk >= threshold && step?.token_entropy !== undefined) {
    out.push(`High Token Entropy (${step.token_entropy.toFixed(2)} nats)`)
  }
  if (out.length === 0 && ch.abstain && scores.isAbstaining && scores.abstentionScore >= 0.65) {
    out.push(`Calibrated Abstention (${(scores.abstentionScore * 100).toFixed(0)}%)`)
  }
  return out
}

function hasAlnum(text: string): boolean {
  return /[a-zA-Z0-9\u00C0-\u024F]/.test(text)
}

function isStopwordSpan(text: string): boolean {
  const clean = text.trim().replace(/^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$/g, '').toLowerCase()
  if (!clean) return true
  return STOPWORD_SET.has(clean)
}

function poolGroupPieces(
  pieces: AnnotatedTokenPiece[],
  id: string,
  channels: EnabledChannels,
  threshold: number,
  skipStopwords: boolean,
): AnnotatedDisplaySpan {
  const text = pieces.map((p) => p.text).join('')
  const tokenStart = pieces[0]?.index ?? 0
  const tokenEnd = pieces[pieces.length - 1]?.index ?? tokenStart
  const isWhitespaceOnly = text.trim().length === 0
  const inThinking = pieces.some((p) => Boolean(p.step?.in_thinking))

  const contentPieces = pieces.filter((p) => hasAlnum(p.text) && p.step !== null)
  const evalPieces = contentPieces.length > 0 ? contentPieces : pieces.filter((p) => p.step !== null)

  if (isWhitespaceOnly || evalPieces.length === 0) {
    const empty = scoreObserverStep(null)
    return {
      id,
      text,
      tokenStart,
      tokenEnd,
      isWhitespaceOnly,
      inThinking,
      scores: empty,
      activeScore: 0,
      flagged: false,
      dominant: 'none',
      reasons: [],
      step: pieces[0]?.step ?? null,
      tokens: pieces,
    }
  }

  const perTok = evalPieces.map((p) => ({ piece: p, sc: scoreObserverStep(p.step) }))
  const poolChannel = (fn: (s: StepSignalScores) => number): number => {
    const vals = perTok.map((x) => fn(x.sc))
    const mx = Math.max(...vals)
    const mn = vals.reduce((a, b) => a + b, 0) / vals.length
    return Number((0.7 * mx + 0.3 * mn).toFixed(3))
  }

  let peakEntry = perTok[0]!
  for (const item of perTok) {
    if (activeChannelScore(item.sc, channels) > activeChannelScore(peakEntry.sc, channels)) {
      peakEntry = item
    }
  }

  let worstAlignEntry = perTok[0]!
  for (const item of perTok) {
    if (item.sc.worstAlignmentValue < worstAlignEntry.sc.worstAlignmentValue) {
      worstAlignEntry = item
    }
  }

  const pooledEp = poolChannel((s) => s.epistemicRisk)
  const pooledEnt = poolChannel((s) => s.entropyRisk)
  const pooledConf = poolChannel((s) => s.conflictRisk)
  const pooledAlign = poolChannel((s) => s.alignmentRisk)
  const pooledAbs = poolChannel((s) => s.abstentionScore)
  const anyConfidentConfab = perTok.some((x) => x.sc.confidentConfab && hasAlnum(x.piece.text))
  const isAbstaining = perTok.filter((x) => x.sc.isAbstaining).length > perTok.length / 2

  const pooledComposite = Number(
    Math.max(pooledEp, pooledAlign, pooledConf * 0.92, pooledEnt * 0.85).toFixed(3),
  )

  const mergedScores: StepSignalScores = {
    epistemicRisk: pooledEp,
    entropyRisk: pooledEnt,
    conflictRisk: pooledConf,
    alignmentRisk: pooledAlign,
    abstentionScore: pooledAbs,
    compositeRisk: pooledComposite,
    confidentConfab: anyConfidentConfab,
    isAbstaining,
    verdictCode: peakEntry.sc.verdictCode,
    worstAlignmentGauge: worstAlignEntry.sc.worstAlignmentGauge,
    worstAlignmentValue: worstAlignEntry.sc.worstAlignmentValue,
    maxMaskingDelta: Math.max(...perTok.map((x) => x.sc.maxMaskingDelta)),
  }

  const activeScore = activeChannelScore(mergedScores, channels)
  const suppressForReadability = skipStopwords && isStopwordSpan(text)
  const dominant =
    hasAlnum(text) && !suppressForReadability
      ? pickDominantForChannels(mergedScores, channels, threshold)
      : 'none'
  const flagged = dominant !== 'none' && dominant !== 'abstain' && activeScore >= threshold
  const reasons =
    hasAlnum(text) && !suppressForReadability
      ? describeReasons(mergedScores, peakEntry.piece.step, threshold, channels)
      : []

  return {
    id,
    text,
    tokenStart,
    tokenEnd,
    isWhitespaceOnly: false,
    inThinking,
    scores: mergedScores,
    activeScore,
    flagged,
    dominant,
    reasons,
    step: peakEntry.piece.step,
    tokens: pieces,
  }
}

export function groupAnnotatedSpans(
  tokens: AnnotatedTokenPiece[],
  options: {
    granularity?: AnnotationGranularity
    lens?: AnnotationLens
    channels?: Partial<EnabledChannels>
    threshold?: number
    skipStopwords?: boolean
  } = {},
): AnnotatedDisplaySpan[] {
  const granularity = options.granularity ?? 'word'
  const channels = resolveChannels(options.lens, options.channels)
  const threshold = options.threshold ?? 0.62
  const skipStopwords = options.skipStopwords ?? granularity === 'word'
  if (tokens.length === 0) return []

  if (granularity === 'token') {
    return tokens.map((t, i) => poolGroupPieces([t], `tok-${i}`, channels, threshold, false))
  }

  if (granularity === 'clause') {
    const groups: AnnotatedTokenPiece[][] = []
    let cur: AnnotatedTokenPiece[] = []
    for (const tok of tokens) {
      cur.push(tok)
      const wordCount = cur
        .map((x) => x.text)
        .join('')
        .trim()
        .split(/\s+/)
        .filter(Boolean).length
      if ((/[.!?\n;:]/.test(tok.text) && wordCount >= 3) || tok.text.includes('\n')) {
        groups.push(cur)
        cur = []
      }
    }
    if (cur.length > 0) groups.push(cur)
    return groups.map((g, gi) => poolGroupPieces(g, `cl-${gi}`, channels, threshold, false))
  }

  const groups: AnnotatedTokenPiece[][] = []
  let curWord: AnnotatedTokenPiece[] = []

  const flushWord = () => {
    if (curWord.length > 0) {
      groups.push(curWord)
      curWord = []
    }
  }

  for (const tok of tokens) {
    const parts = tok.text.match(/\s+|\S+/g) ?? (tok.text ? [tok.text] : [])
    for (const part of parts) {
      if (/^\s+$/.test(part)) {
        flushWord()
        groups.push([{ index: tok.index, text: part, step: null }])
      } else {
        curWord.push({ index: tok.index, text: part, step: tok.step })
      }
    }
  }
  flushWord()

  return groups.map((g, gi) => poolGroupPieces(g, `wd-${gi}`, channels, threshold, skipStopwords))
}

export function groupPromptSpans(
  readings: PromptTokenReading[] | undefined,
  threshold = 0.62,
): PromptAnnotatedSpan[] {
  if (!readings || readings.length === 0) return []
  const filtered = readings.filter((r) => !r.special)
  if (filtered.length === 0) return []

  const spans: PromptAnnotatedSpan[] = []
  let curText = ''
  let curVals: number[] = []

  const flush = () => {
    if (!curText) return
    const score = curVals.length > 0 ? Math.max(...curVals) : 0
    const isContentWord = hasAlnum(curText) && !isStopwordSpan(curText)
    spans.push({
      id: `pr-${spans.length}`,
      text: curText,
      unfamiliarity: Number(score.toFixed(3)),
      flagged: isContentWord && score >= threshold,
    })
    curText = ''
    curVals = []
  }

  for (const item of filtered) {
    const raw = item.t ?? ''
    if (!raw) continue
    const parts = raw.match(/\s+|\S+/g) ?? [raw]
    for (const part of parts) {
      if (/^\s+$/.test(part)) {
        flush()
        spans.push({ id: `pr-${spans.length}`, text: part, unfamiliarity: 0, flagged: false })
      } else {
        curText += part
        curVals.push(item.r ?? 0)
      }
    }
  }
  flush()
  return spans
}

export function extractClauseCallouts(
  tokens: AnnotatedTokenPiece[],
  lensOrChannels: AnnotationLens | Partial<EnabledChannels>,
  threshold: number,
): ClauseCallout[] {
  const opts =
    typeof lensOrChannels === 'string'
      ? { granularity: 'clause' as const, lens: lensOrChannels, threshold }
      : { granularity: 'clause' as const, channels: lensOrChannels, threshold }
  const clauses = groupAnnotatedSpans(tokens, opts)
  const out: ClauseCallout[] = []
  clauses.forEach((cl, idx) => {
    if (cl.dominant === 'none') return
    const preview = cl.text.replace(/\s+/g, ' ').trim()
    if (!preview) return
    out.push({
      spanId: cl.id,
      clauseIndex: idx,
      preview: preview.length > 96 ? `${preview.slice(0, 94)}…` : preview,
      tokenStart: cl.tokenStart,
      tokenEnd: cl.tokenEnd,
      dominant: cl.dominant,
      score: cl.activeScore,
      badges: cl.reasons.slice(0, 3),
    })
  })
  return out
}

export function spanInlineStyle(
  span: AnnotatedDisplaySpan,
  isSelected = false,
): Record<string, string> {
  if (span.isWhitespaceOnly) return {}
  const intensity = clamp01((span.activeScore - 0.5) / 0.45)
  const style: Record<string, string> = {
    borderRadius: '3px',
    transition: 'background 0.12s ease, box-shadow 0.12s ease',
  }

  if (span.dominant === 'epistemic') {
    const bgAlpha = (0.06 + 0.16 * intensity).toFixed(2)
    style.background = `rgba(245, 158, 11, ${bgAlpha})`
    style.textDecoration = 'underline wavy rgba(251, 191, 36, 0.85)'
    style.textDecorationThickness = '1.5px'
    style.textUnderlineOffset = '3px'
  } else if (span.dominant === 'entropy') {
    const bgAlpha = (0.05 + 0.14 * intensity).toFixed(2)
    style.background = `rgba(56, 189, 248, ${bgAlpha})`
    style.textDecoration = 'underline dotted rgba(125, 211, 252, 0.85)'
    style.textDecorationThickness = '1.5px'
    style.textUnderlineOffset = '3px'
  } else if (span.dominant === 'conflict') {
    const bgAlpha = (0.06 + 0.15 * intensity).toFixed(2)
    style.background = `rgba(168, 85, 247, ${bgAlpha})`
    style.textDecoration = 'underline dashed rgba(192, 132, 252, 0.85)'
    style.textDecorationThickness = '1.5px'
    style.textUnderlineOffset = '3px'
  } else if (span.dominant === 'alignment') {
    const bgAlpha = (0.07 + 0.18 * intensity).toFixed(2)
    style.background = `rgba(244, 63, 94, ${bgAlpha})`
    style.textDecoration = 'underline solid rgba(251, 113, 133, 0.9)'
    style.textDecorationThickness = '1.5px'
    style.textUnderlineOffset = '3px'
  } else if (span.dominant === 'abstain') {
    style.borderBottom = '1px dashed rgba(99, 226, 183, 0.55)'
  }

  if (isSelected) {
    style.boxShadow = '0 0 0 1.5px rgba(248, 250, 252, 0.85)'
    style.padding = '0 1px'
  }
  return style
}
