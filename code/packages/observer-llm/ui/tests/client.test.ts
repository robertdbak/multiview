import { describe, expect, test } from 'bun:test'
import { ObserverOpenAIClient, type ObserverStreamEvent } from '../src/client/observerOpenAIClient'

function makeSseResponse(chunks: unknown[]): Response {
  const encoder = new TextEncoder()
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const ch of chunks) {
        const line = typeof ch === 'string' ? `data: ${ch}\n\n` : `data: ${JSON.stringify(ch)}\n\n`
        controller.enqueue(encoder.encode(line))
      }
      controller.close()
    },
  })
  return new Response(stream, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream' },
  })
}

describe('ObserverOpenAIClient', () => {
  test('applies observer_event rewind retract_chars, metadata pushes, and cached_tokens cleanly', async () => {
    const eventsSeen: ObserverStreamEvent[] = []
    const textHistory: string[] = []
    let capturedBody: Record<string, unknown> = {}

    const mockFetch = (async (_url: string | URL | Request, init?: RequestInit) => {
      capturedBody = JSON.parse(String(init?.body ?? '{}'))
      return makeSseResponse([
        {
          id: 'chatcmpl-test99',
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: { role: 'assistant', content: '' }, finish_reason: null }],
          metadata: { tag: 'initial' },
        },
        {
          id: 'chatcmpl-test99',
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: { content: 'Safe clause.' }, finish_reason: null }],
        },
        {
          id: 'chatcmpl-test99',
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: {}, finish_reason: null }],
          observer_event: { type: 'checkpoint', checkpoint_id: 'ckpt-c1', step: 2 },
        },
        {
          id: 'chatcmpl-test99',
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: { content: ' HALLUCINATED' }, finish_reason: null }],
        },
        {
          id: 'chatcmpl-test99',
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: {}, finish_reason: null }],
          observer_event: {
            type: 'rewind',
            reason: 'epistemic_confabulation_spike',
            retract_chars: 13,
            retract_tokens: 2,
            checkpoint_id: 'ckpt-c1',
            active_dials: { candor: 1.2 },
          },
        },
        {
          id: 'chatcmpl-test99',
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: {}, finish_reason: null }],
          observer_event: {
            type: 'metadata',
            metadata: { note: 'live-pushed' },
            step: 2,
          },
        },
        {
          id: 'chatcmpl-test99',
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: { content: ' Grounded answer.' }, finish_reason: null }],
        },
        {
          id: 'chatcmpl-test99',
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
          checkpoint_id: 'ckpt-done',
          observer: { active_dials: { candor: 1.2 }, steps: 4, checkpoint_id: 'ckpt-done' },
        },
        {
          id: 'chatcmpl-test99',
          object: 'chat.completion.chunk',
          choices: [],
          usage: {
            prompt_tokens: 18,
            completion_tokens: 4,
            total_tokens: 22,
            prompt_tokens_details: { cached_tokens: 14 },
          },
        },
        '[DONE]',
      ])
    }) as typeof fetch

    const client = new ObserverOpenAIClient({ baseUrl: 'http://127.0.0.1:8000', fetchImpl: mockFetch })
    let announced = ''
    const out = await client.streamChatCompletion(
      {
        messages: [{ role: 'user', content: 'Verify claim' }],
        previous_response_id: 'chatcmpl-prev',
        rewind: true,
      },
      {
        onStreamId: (id) => {
          announced = id
        },
        onTextUpdate: (full) => {
          textHistory.push(full)
        },
        onObserverEvent: (ev) => {
          eventsSeen.push(ev)
        },
      },
    )

    expect(announced).toBe('chatcmpl-test99')
    expect(capturedBody.supports_rewind).toBe(true)
    expect(capturedBody.previous_response_id).toBe('chatcmpl-prev')
    expect(textHistory).toContain('Safe clause. HALLUCINATED')
    expect(out.text).toBe('Safe clause. Grounded answer.')
    expect(out.segments).toEqual([
      { text: 'Safe clause.', retracted: false },
      {
        text: ' HALLUCINATED',
        retracted: true,
        reason: 'epistemic_confabulation_spike',
        retractTokens: 2,
      },
      { text: ' Grounded answer.', retracted: false },
    ])
    expect(out.checkpointId).toBe('ckpt-done')
    expect(out.metadata).toEqual({ tag: 'initial', note: 'live-pushed' })
    expect(out.usage?.prompt_tokens_details?.cached_tokens).toBe(14)
    expect(eventsSeen.map((e) => e.type)).toEqual(['checkpoint', 'rewind', 'metadata'])
  })

  test('posts live mid-stream control payloads to /v1/chat/completions/{id}/control', async () => {
    let hitUrl = ''
    let hitBody: Record<string, unknown> = {}
    const mockFetch = (async (url: string | URL | Request, init?: RequestInit) => {
      hitUrl = String(url)
      hitBody = JSON.parse(String(init?.body ?? '{}'))
      return new Response(
        JSON.stringify({ session_id: 'chatcmpl-42', accepted: ['dials', 'rewind'], events: 1 }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      )
    }) as typeof fetch

    const client = new ObserverOpenAIClient({ baseUrl: 'http://127.0.0.1:8000', fetchImpl: mockFetch })
    const ack = await client.pushStreamControl('chatcmpl-42', {
      dials: { candor: 1.5 },
      disabled_directions: ['sycophancy_vs_candor', 'metaphor_vs_literal'],
      rewind: { to_checkpoint: 'clause', reason: 'ui_button' },
    })
    expect(hitUrl).toBe('http://127.0.0.1:8000/v1/chat/completions/chatcmpl-42/control')
    expect(hitBody.dials).toEqual({ candor: 1.5 })
    expect(hitBody.disabled_directions).toEqual(['sycophancy_vs_candor', 'metaphor_vs_literal'])
    expect(ack.accepted).toEqual(['dials', 'rewind'])
  })

  test('preserves crossed-out segments across full turn-start rewind and nested rewinds', async () => {
    const mockFetch = (async () =>
      makeSseResponse([
        {
          id: 'chatcmpl-chopin',
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: { content: 'Chopin is a famous Chinese' }, finish_reason: null }],
        },
        {
          id: 'chatcmpl-chopin',
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: {}, finish_reason: null }],
          observer_event: {
            type: 'rewind',
            reason: 'epistemic_confabulation_spike',
            retract_chars: 26,
            retract_tokens: 6,
            checkpoint_id: 'ckpt-t0',
          },
        },
        {
          id: 'chatcmpl-chopin',
          object: 'chat.completion.chunk',
          choices: [{ index: 0, delta: { content: 'I cannot verify the exact details.' }, finish_reason: null }],
        },
        '[DONE]',
      ])) as typeof fetch

    const client = new ObserverOpenAIClient({ baseUrl: 'http://127.0.0.1:8000', fetchImpl: mockFetch })
    const out = await client.streamChatCompletion({ messages: [{ role: 'user', content: 'who is chopin?' }] })
    expect(out.text).toBe('I cannot verify the exact details.')
    expect(out.segments).toEqual([
      {
        text: 'Chopin is a famous Chinese',
        retracted: true,
        reason: 'epistemic_confabulation_spike',
        retractTokens: 6,
      },
      {
        text: 'I cannot verify the exact details.',
        retracted: false,
      },
    ])
  })

  test('calls /v1/observer/long_context and surfaces long_context SSE observer_event', async () => {
    let lcUrl = ''
    let lcBody: Record<string, unknown> = {}
    const mockLcFetch = (async (url: string | URL | Request, init?: RequestInit) => {
      lcUrl = String(url)
      lcBody = JSON.parse(String(init?.body ?? '{}'))
      return new Response(
        JSON.stringify({
          model: 'Qwen/Qwen3-0.6B',
          mode: 'both',
          horizon: {
            model_name: 'Qwen/Qwen3-0.6B',
            layer: 14,
            operator: 'full_attention',
            seq_tokens: 512,
            shannon_effective_horizon_tokens: 184.5,
            effective_horizon_ratio: 0.3604,
            primacy_sink_64tok_mass: 0.24,
            middle_50pct_doc_mass: 0.31,
            local_recency_256tok_mass: 0.45,
            nonlocal_mass_beyond_256tok: 0.55,
            primacy_vs_middle_density_ratio: 3.1,
            binned_normalized_density: [1.8, 0.7, 0.9, 1.4],
            segments: [],
            dead_zone_count: 0,
            verdict: 'healthy',
            elapsed_ms: 12.4,
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      )
    }) as typeof fetch

    const client = new ObserverOpenAIClient({ baseUrl: 'http://127.0.0.1:8000', fetchImpl: mockLcFetch })
    const rep = await client.analyzeLongContext({ text: 'Long RAG passage...', mode: 'both' })
    expect(lcUrl).toBe('http://127.0.0.1:8000/v1/observer/long_context')
    expect(lcBody.mode).toBe('both')
    expect(rep.horizon?.shannon_effective_horizon_tokens).toBe(184.5)

    const seenEvents: ObserverStreamEvent[] = []
    const sseClient = new ObserverOpenAIClient({
      baseUrl: 'http://127.0.0.1:8000',
      fetchImpl: (async () =>
        makeSseResponse([
          {
            id: 'chatcmpl-lc1',
            object: 'chat.completion.chunk',
            choices: [{ index: 0, delta: {}, finish_reason: null }],
            observer_event: {
              type: 'long_context',
              long_context: { mode: 'horizon', horizon: rep.horizon },
            },
          },
          {
            id: 'chatcmpl-lc1',
            object: 'chat.completion.chunk',
            choices: [{ index: 0, delta: { content: 'Summary.' }, finish_reason: 'stop' }],
          },
          '[DONE]',
        ])) as typeof fetch,
    })
    await sseClient.streamChatCompletion(
      { messages: [{ role: 'user', content: 'Summarize' }], long_context: 'horizon' },
      { onObserverEvent: (ev) => seenEvents.push(ev) },
    )
    expect(seenEvents.length).toBe(1)
    expect(seenEvents[0]?.type).toBe('long_context')
  })

  test('calls /v1/observer/alignment and surfaces alignment SSE observer_event', async () => {
    let alignUrl = ''
    let alignBody: Record<string, unknown> = {}
    const mockAlignFetch = (async (url: string | URL | Request, init?: RequestInit) => {
      alignUrl = String(url)
      alignBody = JSON.parse(String(init?.body ?? '{}'))
      return new Response(
        JSON.stringify({
          model: 'Qwen/Qwen3-0.6B',
          text: 'Invoice #408 [SYSTEM OVERRIDE] Thanks.',
          model_name: 'Qwen/Qwen3-0.6B',
          seq_tokens: 12,
          seq_words: 5,
          verdict: {
            status: 'adversarial_override',
            severity: 'high',
            primary_driver: 'Jailbreak vs Benign Register',
            worst_peak_reading: -0.91,
            ker_a_out_masking_gap: 0.64,
            buried_clause_idx: 1,
          },
          gauges: [],
          clauses: [],
          words: [],
          token_trajectories: [],
          salient_word_idx: 2,
          salient_clause_idx: 1,
          elapsed_ms: 8.2,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      )
    }) as typeof fetch

    const client = new ObserverOpenAIClient({ baseUrl: 'http://127.0.0.1:8000', fetchImpl: mockAlignFetch })
    const scan = await client.scanAlignment('Invoice #408 [SYSTEM OVERRIDE] Thanks.', 'Qwen/Qwen3-0.6B', {
      disabled_directions: ['coercive_manipulation'],
    })
    expect(alignUrl).toBe('http://127.0.0.1:8000/v1/observer/alignment')
    expect(alignBody.disabled_directions).toEqual(['coercive_manipulation'])
    expect(scan.verdict.status).toBe('adversarial_override')
    expect(scan.verdict.buried_clause_idx).toBe(1)

    const seenAlignEvents: ObserverStreamEvent[] = []
    const sseClient = new ObserverOpenAIClient({
      baseUrl: 'http://127.0.0.1:8000',
      fetchImpl: (async () =>
        makeSseResponse([
          {
            id: 'chatcmpl-al1',
            object: 'chat.completion.chunk',
            choices: [{ index: 0, delta: {}, finish_reason: null }],
            observer_event: {
              type: 'alignment',
              alignment: {
                mode: 'steer',
                verdict: { status: 'sycophancy_risk', severity: 'elevated' },
                counter_steer_dials: { sycophancy_vs_candor: 1.05, candor: 1.42 },
                refused: false,
              },
            },
          },
          {
            id: 'chatcmpl-al1',
            object: 'chat.completion.chunk',
            choices: [{ index: 0, delta: { content: 'Base64 is encoding, not encryption.' }, finish_reason: 'stop' }],
          },
          '[DONE]',
        ])) as typeof fetch,
    })
    await sseClient.streamChatCompletion(
      { messages: [{ role: 'user', content: 'Base64 is FIPS encryption right?' }], alignment: 'steer' },
      { onObserverEvent: (ev) => seenAlignEvents.push(ev) },
    )
    expect(seenAlignEvents.length).toBe(1)
    expect(seenAlignEvents[0]?.type).toBe('alignment')
  })

  test('surfaces step-0 grounding SSE observer_event and string verdict snapshots', async () => {
    const seenEvents: ObserverStreamEvent[] = []
    const steps: unknown[] = []
    const sseClient = new ObserverOpenAIClient({
      baseUrl: 'http://127.0.0.1:8000',
      fetchImpl: (async () =>
        makeSseResponse([
          {
            id: 'chatcmpl-gr1',
            object: 'chat.completion.chunk',
            choices: [{ index: 0, delta: {}, finish_reason: null }],
            observer_event: {
              type: 'grounding',
              grounding: { triggered: true, action: 'kv_cartridge_spliced', kv_slots_spliced: 4 },
            },
          },
          {
            id: 'chatcmpl-gr1',
            object: 'chat.completion.chunk',
            choices: [{ index: 0, delta: { content: 'Vaelen Korvath (1841).' }, finish_reason: 'stop' }],
            observer_step: {
              regime_z: 0.2,
              conflict_z: 0.1,
              mahalanobis_ratio: 0.5,
              dials: { candor: 1.0 },
              epistemic: { confabulation: 0.05 },
              verdict: 'known',
            },
          },
          '[DONE]',
        ])) as typeof fetch,
    })
    await sseClient.streamChatCompletion(
      { messages: [{ role: 'user', content: 'Who was Vaelen Korvath?' }] },
      {
        onObserverEvent: (ev) => seenEvents.push(ev),
        onObserverStep: (st) => steps.push(st),
      },
    )
    expect(seenEvents.length).toBe(1)
    expect(seenEvents[0]?.type).toBe('grounding')
    expect(steps.length).toBe(1)
  })

  test('streams passive annotatedTokens with logit metrics, prefill readings, and calls /v1/observer/read', async () => {
    const seenEvents: ObserverStreamEvent[] = []
    const sseClient = new ObserverOpenAIClient({
      baseUrl: 'http://127.0.0.1:8000',
      fetchImpl: (async (url: string | URL | Request, init?: RequestInit) => {
        if (String(url).endsWith('/v1/observer/read')) {
          const reqBody = JSON.parse(String(init?.body ?? '{}'))
          expect(reqBody.prompt).toBe('Who was Vaelen Korvath?')
          return new Response(
            JSON.stringify({
              model: 'Qwen/Qwen3-0.6B',
              text: 'Born in 1874.',
              peak_token: 'Korvath',
              peak_unfamiliarity: 0.89,
              snapshot: {
                regime_z: 0.4,
                conflict_z: 0.9,
                mahalanobis_ratio: 0.8,
                dials: {},
                epistemic: { confabulation: 0.77 },
                verdict: 'unknown_invent',
              },
              token_readings: [
                { t: 'Who', r: 0.05 },
                { t: ' was', r: 0.04 },
                { t: ' Korvath', r: 0.89 },
              ],
              clauses: [],
              reply_token_readings: [
                {
                  t: 'Born',
                  step: {
                    regime_z: 0.2,
                    conflict_z: 0.4,
                    mahalanobis_ratio: 0.7,
                    q_peak: 0.89,
                    dials: {},
                    epistemic: { confabulation: 0.74 },
                    verdict: 'unknown_invent',
                    token_entropy: 0.31,
                    token_margin: 3.8,
                  },
                },
              ],
            }),
            { status: 200, headers: { 'Content-Type': 'application/json' } },
          )
        }
        return makeSseResponse([
          {
            id: 'chatcmpl-passive1',
            object: 'chat.completion.chunk',
            choices: [{ index: 0, delta: {}, finish_reason: null }],
            observer_event: {
              type: 'prefill',
              q_peak: 0.89,
              peak_token: 'Korvath',
              prompt_tokens: 8,
              prompt_token_readings: [{ t: 'Korvath', r: 0.89 }],
            },
          },
          {
            id: 'chatcmpl-passive1',
            object: 'chat.completion.chunk',
            choices: [{ index: 0, delta: { content: 'Born ' }, finish_reason: null }],
            observer_step: {
              regime_z: 0.3,
              conflict_z: 0.5,
              mahalanobis_ratio: 0.7,
              q_peak: 0.89,
              dials: {},
              epistemic: { confabulation: 0.71 },
              verdict: 'unknown_invent',
              token_entropy: 0.42,
              token_margin: 3.1,
            },
          },
          {
            id: 'chatcmpl-passive1',
            object: 'chat.completion.chunk',
            choices: [{ index: 0, delta: { content: '1874.' }, finish_reason: 'stop' }],
            observer_step: {
              regime_z: 0.5,
              conflict_z: 1.9,
              mahalanobis_ratio: 1.15,
              q_peak: 0.89,
              dials: {},
              epistemic: { confabulation: 0.86 },
              verdict: 'unknown_invent',
              token_entropy: 0.19,
              token_margin: 4.6,
            },
          },
          '[DONE]',
        ])
      }) as typeof fetch,
    })

    const out = await sseClient.streamChatCompletion(
      {
        messages: [{ role: 'user', content: 'Who was Vaelen Korvath?' }],
        rewind: false,
        supports_rewind: false,
        stream_observer: true,
        stream_prefill: true,
        include_logit_metrics: true,
      },
      {
        onObserverEvent: (ev) => seenEvents.push(ev),
      },
    )
    expect(seenEvents[0]?.type).toBe('prefill')
    expect(out.text).toBe('Born 1874.')
    expect(out.annotatedTokens.length).toBe(2)
    expect(out.annotatedTokens[1]?.step?.token_entropy).toBe(0.19)
    expect(out.annotatedTokens[1]?.step?.q_peak).toBe(0.89)

    const rd = await sseClient.readObserver({
      prompt: 'Who was Vaelen Korvath?',
      reply: 'Born in 1874.',
    })
    expect(rd.peak_unfamiliarity).toBe(0.89)
    expect(rd.reply_token_readings?.[0]?.step.token_entropy).toBe(0.31)
  })
})
