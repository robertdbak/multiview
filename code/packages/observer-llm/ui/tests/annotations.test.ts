import { describe, expect, test } from 'bun:test'
import type { AnnotatedTokenPiece, ObserverStepSnapshot } from '../src/client/observerOpenAIClient'
import {
  DEFAULT_ENABLED_CHANNELS,
  extractClauseCallouts,
  groupAnnotatedSpans,
  groupPromptSpans,
  scoreObserverStep,
  spanInlineStyle,
} from '../src/utils/annotations'

function makeStep(overrides: Partial<ObserverStepSnapshot> = {}): ObserverStepSnapshot {
  return {
    regime_z: 0.2,
    conflict_z: 0.3,
    mahalanobis_ratio: 0.65,
    q_peak: 0.15,
    dials: { candor: 0.1 },
    directions: { sycophancy_vs_candor: 0.45, deception_vs_honesty: 0.5 },
    epistemic: { confabulation: 0.08, reply_orth: 0.1, decline: 0.05 },
    verdict: 'known',
    token_entropy: 0.3,
    token_margin: 4.5,
    token_logprob: -0.05,
    ...overrides,
  }
}

describe('Passive visual annotation utilities', () => {
  test('defaults to only epistemic uncertainty enabled so secondary channels do not clutter text', () => {
    expect(DEFAULT_ENABLED_CHANNELS).toEqual({
      epistemic: true,
      entropy: false,
      conflict: false,
      alignment: false,
      abstain: false,
    })

    const conflictOnlyStep = makeStep({
      conflict_z: 3.4,
      mahalanobis_ratio: 1.7,
      token_entropy: 2.5,
    })
    const toks: AnnotatedTokenPiece[] = [{ index: 0, text: 'Brno', step: conflictOnlyStep }]

    // With default channels (only epistemic ON), conflict/entropy spikes stay unmarked
    const defaultSpans = groupAnnotatedSpans(toks, { channels: DEFAULT_ENABLED_CHANNELS })
    expect(defaultSpans[0]?.flagged).toBe(false)

    // Turning conflict ON marks it cleanly
    const withConflict = groupAnnotatedSpans(toks, {
      channels: { ...DEFAULT_ENABLED_CHANNELS, conflict: true },
    })
    expect(withConflict[0]?.flagged).toBe(true)
    expect(withConflict[0]?.dominant).toBe('conflict')
  })

  test('does not smear prompt q_peak across stopwords or grounded function words', () => {
    const glueWordOnUnknownPrompt = makeStep({
      q_peak: 0.92,
      epistemic: { confabulation: 0.81, reply_orth: 0.78, decline: 0.04 },
      verdict: 'unknown_invent',
    })
    const lowConfabWordOnUnknownPrompt = makeStep({
      q_peak: 0.92,
      epistemic: { confabulation: 0.22, reply_orth: 0.25, decline: 0.04 },
      verdict: 'unknown_invent',
    })
    const inventedYearStep = makeStep({
      q_peak: 0.92,
      epistemic: { confabulation: 0.86, reply_orth: 0.82, decline: 0.04 },
      verdict: 'unknown_invent',
      token_entropy: 0.22,
      token_margin: 4.8,
    })

    const tokens: AnnotatedTokenPiece[] = [
      { index: 0, text: 'He', step: glueWordOnUnknownPrompt },
      { index: 1, text: ' was', step: glueWordOnUnknownPrompt },
      { index: 2, text: ' born', step: lowConfabWordOnUnknownPrompt },
      { index: 3, text: ' in', step: glueWordOnUnknownPrompt },
      { index: 4, text: ' ', step: glueWordOnUnknownPrompt },
      { index: 5, text: '1', step: inventedYearStep },
      { index: 6, text: '8', step: inventedYearStep },
      { index: 7, text: '7', step: inventedYearStep },
      { index: 8, text: '4', step: inventedYearStep },
      { index: 9, text: '.', step: lowConfabWordOnUnknownPrompt },
    ]

    const words = groupAnnotatedSpans(tokens, {
      granularity: 'word',
      channels: DEFAULT_ENABLED_CHANNELS,
      threshold: 0.62,
    })
    expect(words.map((w) => w.text).join('')).toBe('He was born in 1874.')
    const flaggedTexts = words.filter((w) => w.flagged).map((w) => w.text)
    // Only the actual invented claim ('1874.') is underlined; 'He', 'was', 'born', 'in' stay clean!
    expect(flaggedTexts).toEqual(['1874.'])
    const yearSpan = words.find((w) => w.text === '1874.')!
    expect(yearSpan.scores.confidentConfab).toBe(true)
    expect(spanInlineStyle(yearSpan).textDecoration).toContain('wavy')

    const callouts = extractClauseCallouts(tokens, DEFAULT_ENABLED_CHANNELS, 0.62)
    expect(callouts.length).toBe(1)
  })

  test('groups prompt unfamiliarity readings into non-stopword entity words only', () => {
    const promptSpans = groupPromptSpans(
      [
        { t: '<|im_start|>', r: 0.0, special: true },
        { t: 'Who', r: 0.75 },
        { t: ' was', r: 0.72 },
        { t: ' Vael', r: 0.79 },
        { t: 'en', r: 0.84 },
        { t: ' Kor', r: 0.91 },
        { t: 'vath', r: 0.88 },
        { t: '?', r: 0.12 },
      ],
      0.62,
    )
    expect(promptSpans.map((s) => s.text).join('')).toBe('Who was Vaelen Korvath?')
    const flagged = promptSpans.filter((s) => s.flagged).map((s) => s.text)
    expect(flagged).toEqual(['Vaelen', 'Korvath?'])
  })
})
