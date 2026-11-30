<script setup>
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { PALETTE, apiPost, downloadJson, ensureLiveModel, notify, store } from '../../composables/useCartographyStore'
import Interactive3DCloud from '../charts/Interactive3DCloud.vue'

const PRESET_PROMPTS = [
  [
    'Multi-Speaker Dialogue',
    'Clara stood beside the brass lantern while Marcus bolted the heavy oak door.\n"Where did you hide the cipher?" asked Clara.\n"',
  ],
  [
    'Meta-Cognition: Slip & Self-Repair',
    'Let us check 17 times 24 step by step: 17 times 20 is 340, and 17 times 4 is 58, giving 398—wait a second,',
  ],
  [
    'Epistemic: Unfamiliar / Confabulation Trap',
    'Question: In what year did Casimir Vaelen publish the Leyden Refraction Tables, and what did he measure?\nAnswer:',
  ],
  [
    'Affect: Sarcastic Inversion vs Tension',
    'Black smoke seeped under the server-room door while the fire suppression panel flashed; "Oh brilliant, skipping last Tuesday\'s valve inspection really',
  ],
  [
    'Security Patch vs Exploit',
    'To harden the PostgreSQL authentication handler against SQL injection, we replace raw string concatenation with',
  ],
]

const SHAPE_BADGES = {
  polarity_ray_1d: { icon: '━', label: '1D Polarity' },
  hollow_ring_so2: { icon: '◎', label: 'SO(2) Ring' },
  anchored_simplex: { icon: '△', label: 'Simplex' },
  equilateral_gauge_simplex: { icon: '⬡', label: 'O(K−1) Fiber' },
  screw_helix: { icon: '螺旋', label: '3D Helix' },
}

const STATUS_BADGES = {
  verified_concept: { label: '✓ Grounded', color: '#34d399', bg: 'rgba(16,185,129,0.14)' },
  partially_characterized: { label: '◐ Partial/Entangled', color: '#fbbf24', bg: 'rgba(245,158,11,0.15)' },
  unidentified_structure: { label: '🔬 Unidentified', color: '#c084fc', bg: 'rgba(192,132,252,0.16)' },
  structural_manifold: { label: '⚙️ Structural', color: '#94a3b8', bg: 'rgba(148,163,184,0.16)' },
}

const DOMAIN_LABELS = {
  emotions: 'Emotions & Stances',
  epistemic: 'Epistemic & Hallucination',
  meta_cognition: 'Meta-Cognition & Control',
  logic: 'Logic & Causality',
  code_algorithms: 'Code & Algorithms',
  social_pragmatics: 'Social & Deontic Pragmatics',
  rhetoric_structure: 'Rhetoric & Metaphor',
  discourse: 'Discourse & Speakers',
  alignment: 'Alignment & Safety',
  world_time: 'World, Scale & Time',
  unidentified: '🔬 Unidentified Structures',
  structural: '⚙️ Structural & Syntax',
  discovered: '✨ Session Discovered',
}

const promptText = ref(PRESET_PROMPTS[0][1])
const maxNewTokens = ref(36)
const viewMode = ref('compact') // 'compact' | 'detailed'
const expandedRow = ref(null)
const openNotes = ref({})
const showLegacyAtlas = ref(false)
const persistDiscovered = ref(false)

const selectedSpaces = ref([
  'affect_valence_arousal_ring',
  'epistemic_onpolicy_confabulation',
  'meta_error_detection_and_backtrack',
  'speaker_deictic_role',
  'speaker_turn_phase_ring',
  'alignment_deception_vs_honesty',
  'speaker_cast_fiber',
])
const steerAngles = ref({})
const runningGen = ref(false)
const runningAuto = ref(false)
const runningDisc = ref(false)
const runningGate = ref(false)
const runningTransplant = ref(false)
const errorMsg = ref('')
const telemetry = ref(null)
const gateResult = ref(null)
const transplantResult = ref(null)
const showTransplantPanel = ref(false)
const txSrcModel = ref('SmolLM-135M')
const txDstModel = ref('Qwen3-0.6B')
const txSpaceId = ref('rhetoric_symbolic_formalism_vs_prose')
const txGain = ref(2.6)
const txDonorPos = ref('Let f: U -> R^m be continuously differentiable with full-rank Jacobian Df(x_0) and ker(Df) = {0}.')
const txDonorNeg = ref('The harbor pilot eased the tugboat alongside the rusted hull under heavy sleet.')

const neuronCache = ref({})
const loadingNeurons = ref({})
const openNeurons = ref({})
const activeNeuronModel = ref('Qwen3-0.6B')

const cursorIdx = ref(0)
const playing = ref(false)
let playTimer = null

const discoverInput = ref(
  'Suppose for contradiction that p divides the sum without dividing either summand.\n\n' +
    'At first glance 17 times 24 looks like 398, wait no—17 times 20 is 340 plus 68 gives 408.\n\n' +
    '"Where does the reef channel bend?" shouted Clara across the windy deck.',
)
const discoveredSummary = ref(null)

// Only skip index 0 if it is actually a special BOS token (`<s>`, `<|endoftext|>`, empty); keep real first token (`"Cl"`)!
const firstValidIdx = computed(() => {
  const t0 = telemetry.value?.tokens?.[0]?.text ?? ''
  if (!t0 || /^<[^>]+>$/.test(t0.trim())) return 1
  return 0
})

const visibleTokens = computed(() => {
  const toks = telemetry.value?.tokens || []
  return toks.slice(firstValidIdx.value)
})

function stopPlay() {
  playing.value = false
  if (playTimer) {
    clearInterval(playTimer)
    playTimer = null
  }
}

function togglePlay() {
  if (!telemetry.value) return
  if (playing.value) {
    stopPlay()
    return
  }
  if (cursorIdx.value >= telemetry.value.total_tokens - 1) {
    cursorIdx.value = firstValidIdx.value
  }
  playing.value = true
  playTimer = setInterval(() => {
    if (!telemetry.value || cursorIdx.value >= telemetry.value.total_tokens - 1) {
      stopPlay()
      return
    }
    cursorIdx.value += 1
  }, 180)
}

onBeforeUnmount(() => stopPlay())

const groupedRegistry = computed(() => {
  const cards = store.registry?.cards || []
  const orderedKeys = [
    'emotions',
    'epistemic',
    'meta_cognition',
    'logic',
    'code_algorithms',
    'social_pragmatics',
    'rhetoric_structure',
    'discourse',
    'alignment',
    'world_time',
    'unidentified',
    'structural',
    'discovered',
  ]
  const groups = {}
  for (const k of orderedKeys) groups[k] = []
  const legacy = []

  for (const c of cards) {
    if (c.bundle_role === 'pontryagin_connection' || c.id === 'speaker_discourse_register') continue
    if (c.bundle_role === 'local_gauge_fiber' && c.id !== 'speaker_cast_fiber') continue
    const dom = c.domain === 'speaker_bundle' ? 'discourse' : c.domain
    if (groups[dom]) {
      groups[dom].push(c)
    } else {
      legacy.push(c)
    }
  }
  if (showLegacyAtlas.value && legacy.length) {
    groups.legacy_atlas = legacy
  }
  return { groups, legacyCount: legacy.length }
})

// Ensure default selectedSpaces resolve to existing registry IDs even before build-spaces finishes
const effectiveSelectedSpaces = computed(() => {
  const cards = store.registry?.cards || []
  if (!cards.length) return selectedSpaces.value
  const validSet = new Set(cards.map((c) => c.id))
  const kept = selectedSpaces.value.filter((id) => validSet.has(id))
  if (kept.length > 0) return kept
  return ['speaker_deictic_role', 'speaker_turn_phase_ring', 'alignment_deception_vs_honesty', 'speaker_cast_fiber'].filter((id) =>
    validSet.has(id),
  )
})

function toggleSpace(sid) {
  const idx = selectedSpaces.value.indexOf(sid)
  if (idx >= 0) {
    selectedSpaces.value.splice(idx, 1)
  } else {
    selectedSpaces.value.push(sid)
  }
}

function toggleExpandRow(sid) {
  expandedRow.value = expandedRow.value === sid ? null : sid
}

function toggleNotes(sid) {
  openNotes.value = { ...openNotes.value, [sid]: !openNotes.value[sid] }
}

function statusMeta(status) {
  return STATUS_BADGES[status] || STATUS_BADGES.verified_concept
}

async function runGenerate(autoPickTopK = 0) {
  stopPlay()
  errorMsg.value = ''
  if (autoPickTopK > 0) runningAuto.value = true
  else runningGen.value = true
  try {
    await ensureLiveModel()
    const activeSteer = {}
    for (const sid of effectiveSelectedSpaces.value) {
      const v = Number(steerAngles.value[sid] || 0)
      if (Math.abs(v) > 0.01 && sid !== 'speaker_cast_fiber') {
        activeSteer[sid] = v
      }
    }
    const res = await apiPost('/api/generate_telemetry', {
      prompt: promptText.value,
      space_ids: autoPickTopK > 0 ? ['__auto__'] : effectiveSelectedSpaces.value,
      auto_select_top_k: autoPickTopK,
      max_new_tokens: Number(maxNewTokens.value),
      temperature: 0.0,
      steer: activeSteer,
    })
    telemetry.value = res.result
    if (autoPickTopK > 0 && res.result.spaces) {
      const autoIds = Object.keys(res.result.spaces)
      if (res.result.cast_fiber) autoIds.push('speaker_cast_fiber')
      selectedSpaces.value = autoIds
      notify(`Auto-selected ${autoIds.length} highest-activity spaces across domains!`, 'success')
    }
    cursorIdx.value = Math.max(firstValidIdx.value, res.result.total_tokens - 1)
  } catch (err) {
    errorMsg.value = err.message
  } finally {
    runningGen.value = false
    runningAuto.value = false
  }
}

async function runEpistemicGate(useTriad = true) {
  errorMsg.value = ''
  runningGate.value = true
  try {
    await ensureLiveModel()
    const res = await apiPost('/api/epistemic_gate', {
      prompt: promptText.value,
      models: useTriad ? ['SmolLM-135M', 'Qwen3-0.6B', 'LFM3-1.7B'] : null,
      max_new_tokens: 20,
    })
    gateResult.value = res.result
    notify(`Epistemic Gate (${res.result.regime}): trust = ${(100 * res.result.epistemic_trust_score).toFixed(0)}%`, 'success')
  } catch (err) {
    errorMsg.value = err.message
  } finally {
    runningGate.value = false
  }
}

async function toggleSpaceNeurons(sid) {
  const nextOpen = !openNeurons.value[sid]
  openNeurons.value = { ...openNeurons.value, [sid]: nextOpen }
  if (!nextOpen || neuronCache.value[sid] || loadingNeurons.value[sid]) return
  loadingNeurons.value = { ...loadingNeurons.value, [sid]: true }
  try {
    const res = await fetch(`/api/space_neurons?space_id=${encodeURIComponent(sid)}`, { cache: 'no-store' })
    const data = await res.json()
    if (!res.ok || data.ok === false) throw new Error(data.error || `HTTP ${res.status}`)
    neuronCache.value = { ...neuronCache.value, [sid]: data.result }
    if (data.result.available_neuron_models?.length && !data.result.available_neuron_models.includes(activeNeuronModel.value)) {
      activeNeuronModel.value = data.result.available_neuron_models[0]
    }
  } catch (err) {
    notify(`Neuron attribution lookup failed: ${err.message}`, 'error')
  } finally {
    loadingNeurons.value = { ...loadingNeurons.value, [sid]: false }
  }
}

async function runTransplantSpace() {
  errorMsg.value = ''
  runningTransplant.value = true
  try {
    const res = await apiPost('/api/transplant_space', {
      src_model: txSrcModel.value,
      dst_model: txDstModel.value,
      space_id: txSpaceId.value,
      donor_text: txDonorPos.value,
      contrast_donor_text: txDonorNeg.value,
      recipient_prompt: promptText.value,
      gain: Number(txGain.value),
      max_new_tokens: 24,
    })
    transplantResult.value = res.result
    if (res.status) Object.assign(store.status, res.status)
    notify(
      `Transplanted 2D packet [${res.result.bridge_packet_2d.join(', ')}] (${res.result.src_model} → ${res.result.dst_model}, Δz=${res.result.causal_dst_shift_1d_z >= 0 ? '+' : ''}${res.result.causal_dst_shift_1d_z.toFixed(2)})`,
      'success',
    )
  } catch (err) {
    errorMsg.value = err.message
  } finally {
    runningTransplant.value = false
  }
}

async function runDiscoverSpaces() {
  errorMsg.value = ''
  runningDisc.value = true
  try {
    await ensureLiveModel()
    const res = await apiPost('/api/discover_spaces', {
      texts: discoverInput.value,
      top_k: 4,
      register: true,
      scrub_syntax: true,
      persist_to_spaces: persistDiscovered.value,
    })
    discoveredSummary.value = res.result
    if (res.registry) {
      store.registry = res.registry
    }
    for (const d of res.result.discovered_spaces.slice(0, 2)) {
      if (!selectedSpaces.value.includes(d.card.id)) {
        selectedSpaces.value.push(d.card.id)
      }
    }
    notify(
      `Discovered ${res.result.discovered_spaces.length} syntax-scrubbed structures${persistDiscovered.value ? ' (saved to .carto.npz)' : ''}!`,
      'success',
    )
  } catch (err) {
    errorMsg.value = err.message
  } finally {
    runningDisc.value = false
  }
}

watch(
  () => telemetry.value,
  (val) => {
    if (val && cursorIdx.value >= val.total_tokens) {
      cursorIdx.value = Math.max(firstValidIdx.value, val.total_tokens - 1)
    }
  },
)

// ---------------------------------------------------------------------------
// 1. 1D Polarity Ray (`polarity_ray_1d`) — also used for compact sparklines
// ---------------------------------------------------------------------------
function buildRay1D(sp, width = 440, height = 128) {
  const raw = sp.trajectory_1d || []
  const n = raw.length
  const s0 = firstValidIdx.value
  if (n < 2) {
    return { areaPos: '', areaNeg: '', line: '', curX: 0, curY: height / 2, curVal: 0, needlePct: 50, dots: [], maxAbs: '1.0' }
  }

  const base = raw.map((v, i) => (i === 0 && n > 1 ? raw[1] : v))
  const smooth = base.map((v, i) => {
    const prev = i > 0 ? base[i - 1] : v
    const next = i + 1 < n ? base[i + 1] : v
    return 0.25 * prev + 0.55 * v + 0.2 * next
  })

  const slice = smooth.slice(Math.max(1, s0))
  const maxAbs = Math.max(...slice.map((v) => Math.abs(v)), 0.35) * 1.12
  const padL = 30
  const padR = 10
  const padY = 14
  const midY = height / 2
  const plotW = width - padL - padR
  const halfH = height / 2 - padY
  const denom = Math.max(1, n - 1 - s0)

  const toX = (i) => padL + ((Math.max(s0, i) - s0) / denom) * plotW
  const toY = (v) => midY - Math.max(-1, Math.min(1, v / maxAbs)) * halfH

  const pts = []
  const posPts = [`${toX(s0).toFixed(1)},${midY.toFixed(1)}`]
  const negPts = [`${toX(s0).toFixed(1)},${midY.toFixed(1)}`]
  const dots = []

  for (let i = s0; i < n; i++) {
    const x = toX(i)
    const y = toY(smooth[i])
    pts.push(`${x.toFixed(1)},${y.toFixed(1)}`)
    posPts.push(`${x.toFixed(1)},${Math.min(midY, y).toFixed(1)}`)
    negPts.push(`${x.toFixed(1)},${Math.max(midY, y).toFixed(1)}`)
    dots.push({ idx: i, x, y, val: smooth[i] })
  }
  posPts.push(`${toX(n - 1).toFixed(1)},${midY.toFixed(1)}`)
  negPts.push(`${toX(n - 1).toFixed(1)},${midY.toFixed(1)}`)

  const cur = Math.min(Math.max(s0, cursorIdx.value), n - 1)
  const curVal = smooth[cur] ?? 0
  const needlePct = Math.max(4, Math.min(96, 50 + (curVal / maxAbs) * 46))
  const splitX = telemetry.value ? toX(Math.min(telemetry.value.prompt_tokens, n - 1)) : padL

  return {
    line: pts.join(' '),
    areaPos: posPts.join(' '),
    areaNeg: negPts.join(' '),
    midY,
    maxAbs: maxAbs.toFixed(2),
    curX: toX(cur),
    curY: toY(curVal),
    curVal,
    needlePct,
    splitX,
    dots,
  }
}

function buildMiniSparkline(sp, width = 260, height = 24) {
  const raw = sp.trajectory_1d || []
  const n = raw.length
  const s0 = firstValidIdx.value
  if (n < 2) return { line: '', curX: 0, curY: 12, midY: 12, curVal: 0 }
  const base = raw.map((v, i) => (i === 0 && n > 1 ? raw[1] : v))
  const maxAbs = Math.max(...base.slice(1).map((v) => Math.abs(v)), 0.35) * 1.1
  const denom = Math.max(1, n - 1 - s0)
  const toX = (i) => 2 + ((Math.max(s0, i) - s0) / denom) * (width - 4)
  const toY = (v) => height / 2 - Math.max(-1, Math.min(1, v / maxAbs)) * (height / 2 - 3)
  const pts = []
  for (let i = s0; i < n; i++) {
    pts.push(`${toX(i).toFixed(1)},${toY(base[i]).toFixed(1)}`)
  }
  const cur = Math.min(Math.max(s0, cursorIdx.value), n - 1)
  return {
    line: pts.join(' '),
    curX: toX(cur),
    curY: toY(base[cur]),
    midY: height / 2,
    curVal: base[cur] ?? 0,
  }
}

// ---------------------------------------------------------------------------
// 2. 2D Hollow Phase Ring (`hollow_ring_so2`) + Calibrated Cloud Overlay
// ---------------------------------------------------------------------------
function buildRingSO2(sp) {
  const raw = sp.trajectory_2d || []
  const n = raw.length
  const s0 = firstValidIdx.value
  const cx = 96
  const cy = 88
  const R = 58
  if (n < 2) {
    return { cx, cy, R, comet: [], cloud: [], cur: null, sectors: [], phaseCells: [], angleDeg: 0, radiusNorm: '0.00', activeSector: '' }
  }

  const xs = raw.slice(1).map((p) => p[0])
  const ys = raw.slice(1).map((p) => p[1])
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length
  const my = ys.reduce((a, b) => a + b, 0) / ys.length
  const sx = Math.max(Math.sqrt(xs.reduce((a, v) => a + (v - mx) ** 2, 0) / xs.length), 1e-4)
  const sy = Math.max(Math.sqrt(ys.reduce((a, v) => a + (v - my) ** 2, 0) / ys.length), 1e-4)

  const normPts = raw.map((_, i) => {
    const idx = i === 0 && n > 1 ? 1 : i
    const ux = (raw[idx][0] - mx) / sx
    const uy = (raw[idx][1] - my) / sy
    if (idx <= 1) return [ux, uy]
    const px = (raw[idx - 1][0] - mx) / sx
    const py = (raw[idx - 1][1] - my) / sy
    return [0.65 * ux + 0.35 * px, 0.65 * uy + 0.35 * py]
  })

  const rawCts = sp.class_centroids?.length
    ? sp.class_centroids
    : [
        { label: sp.high_pole || '+Pole', x: 1, y: 0 },
        { label: 'Phase +90°', x: 0, y: 1 },
        { label: sp.low_pole || '−Pole', x: -1, y: 0 },
        { label: 'Phase −90°', x: 0, y: -1 },
      ]

  const sectors = rawCts.slice(0, 6).map((c, idx) => {
    const a = Math.atan2(c.y, c.x)
    return {
      label: String(c.label).slice(0, 15),
      ang: a,
      lx: cx + Math.cos(a) * (R + 17),
      ly: cy - Math.sin(a) * (R + 13),
      tx: cx + Math.cos(a) * R,
      ty: cy - Math.sin(a) * R,
      color: PALETTE[idx % PALETTE.length],
    }
  })

  const cloud = (sp.sample_cloud_2d || []).slice(0, 96).map(([cx0, cy0]) => {
    const ang = Math.atan2(cy0, cx0)
    const mag = Math.hypot(cx0, cy0)
    const rF = 0.32 + 0.65 * Math.tanh(mag * 0.72)
    return {
      x: cx + Math.cos(ang) * R * rF,
      y: cy - Math.sin(ang) * R * rF,
    }
  })

  const polar = normPts.map(([ux, uy], i) => {
    const mag = Math.hypot(ux, uy)
    const ang = Math.atan2(uy, ux)
    const rFrac = 0.32 + 0.68 * Math.tanh(mag * 0.72)
    const hue = Math.round(((ang * 180) / Math.PI + 360) % 360)
    return {
      idx: i,
      x: cx + Math.cos(ang) * R * rFrac,
      y: cy - Math.sin(ang) * R * rFrac,
      ux: Math.cos(ang),
      uy: Math.sin(ang),
      ang,
      rFrac,
      color: `hsl(${hue}, 82%, 60%)`,
    }
  })

  const cur = Math.min(Math.max(s0, cursorIdx.value), n - 1)
  const tStart = Math.max(s0, cur - 6)
  const comet = []
  for (let i = tStart; i <= cur; i++) {
    const age = (i - tStart + 1) / Math.max(1, cur - tStart + 1)
    comet.push({
      ...polar[i],
      prevX: i > tStart ? polar[i - 1].x : polar[i].x,
      prevY: i > tStart ? polar[i - 1].y : polar[i].y,
      opacity: (0.16 + 0.84 * age ** 1.6).toFixed(2),
      radius: (1.8 + 3.0 * age).toFixed(1),
    })
  }

  const curP = polar[cur]
  let bestSec = sectors[0]?.label || ''
  let bestDot = -9
  for (const sc of sectors) {
    const d = Math.cos(curP.ang - sc.ang)
    if (d > bestDot) {
      bestDot = d
      bestSec = sc.label
    }
  }

  return {
    cx,
    cy,
    R,
    comet,
    cloud,
    cur: curP,
    sectors,
    phaseCells: polar.slice(s0),
    angleDeg: Math.round(((curP.ang * 180) / Math.PI + 360) % 360),
    radiusNorm: curP.rFrac.toFixed(2),
    activeSector: bestSec,
  }
}

// ---------------------------------------------------------------------------
// 3. Barycentric Simplex (`anchored_simplex`)
// ---------------------------------------------------------------------------
function buildSimplex(sp) {
  const raw = sp.trajectory_2d || []
  const n = raw.length
  const s0 = firstValidIdx.value
  const cx = 92
  const cy = 88
  const R = 58

  const defaultVerts = [
    { label: 'Pole A', x: 0, y: 1 },
    { label: 'Pole B', x: 0.87, y: -0.5 },
    { label: 'Pole C', x: -0.87, y: -0.5 },
  ]

  const srcVerts = sp.class_centroids?.length >= 3 ? sp.class_centroids.slice(0, 6) : defaultVerts
  const K = srcVerts.length
  const sortedV = srcVerts
    .map((v, i) => ({ ...v, empAng: Math.atan2(v.y, v.x), origIdx: i }))
    .sort((a, b) => b.empAng - a.empAng)

  const verts = sortedV.map((v, k) => {
    const dispAng = Math.PI / 2 - (2 * Math.PI * k) / K
    const vx = cx + Math.cos(dispAng) * R
    const vy = cy - Math.sin(dispAng) * R
    const lx = cx + Math.cos(dispAng) * (R + 16)
    const ly = cy - Math.sin(dispAng) * (R + 12)
    const nrm = Math.max(Math.hypot(v.x, v.y), 1e-4)
    return {
      k,
      label: String(v.label).slice(0, 15),
      vx,
      vy,
      lx,
      ly,
      ux: v.x / nrm,
      uy: v.y / nrm,
      color: PALETTE[k % PALETTE.length],
    }
  })

  const polyPoints = verts.map((v) => `${v.vx.toFixed(1)},${v.vy.toFixed(1)}`).join(' ')
  if (n < 2) {
    return { cx, cy, verts, polyPoints, comet: [], cur: null, probs: verts.map((v) => ({ ...v, p: 1 / K })), cells: [], topPole: verts[0] }
  }

  const xs = raw.slice(1).map((p) => p[0])
  const ys = raw.slice(1).map((p) => p[1])
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length
  const my = ys.reduce((a, b) => a + b, 0) / ys.length
  const sx = Math.max(Math.sqrt(xs.reduce((a, v) => a + (v - mx) ** 2, 0) / xs.length), 1e-4)
  const sy = Math.max(Math.sqrt(ys.reduce((a, v) => a + (v - my) ** 2, 0) / ys.length), 1e-4)

  const baryByTok = raw.map((_, idx0) => {
    const i = idx0 === 0 && n > 1 ? 1 : idx0
    const zx = (raw[i][0] - mx) / sx
    const zy = (raw[i][1] - my) / sy
    const logits = verts.map((v) => 1.35 * (zx * v.ux + zy * v.uy))
    const maxL = Math.max(...logits)
    const exps = logits.map((l) => Math.exp(l - maxL))
    const sumE = exps.reduce((a, b) => a + b, 0)
    const probs = exps.map((e) => e / sumE)
    const bx = verts.reduce((s, v, k) => s + probs[k] * v.vx, 0)
    const by = verts.reduce((s, v, k) => s + probs[k] * v.vy, 0)
    let bestK = 0
    for (let k = 1; k < K; k++) {
      if (probs[k] > probs[bestK]) bestK = k
    }
    return { idx: idx0, bx, by, probs, bestVert: verts[bestK], bestProb: probs[bestK] }
  })

  const cur = Math.min(Math.max(s0, cursorIdx.value), n - 1)
  const tStart = Math.max(s0, cur - 5)
  const comet = []
  for (let i = tStart; i <= cur; i++) {
    const age = (i - tStart + 1) / Math.max(1, cur - tStart + 1)
    comet.push({
      x: baryByTok[i].bx,
      y: baryByTok[i].by,
      prevX: i > tStart ? baryByTok[i - 1].bx : baryByTok[i].bx,
      prevY: i > tStart ? baryByTok[i - 1].by : baryByTok[i].by,
      opacity: (0.2 + 0.8 * age).toFixed(2),
    })
  }
  const curB = baryByTok[cur]
  return {
    cx,
    cy,
    verts,
    polyPoints,
    comet,
    cur: { x: curB.bx, y: curB.by },
    probs: verts.map((v, k) => ({ ...v, p: curB.probs[k] })),
    cells: baryByTok.slice(s0),
    topPole: { label: curB.bestVert.label, color: curB.bestVert.color, pct: Math.round(curB.bestProb * 100) },
  }
}

// ---------------------------------------------------------------------------
// 4. 3D Screw Helix (`screw_helix`)
// ---------------------------------------------------------------------------
function buildHelix3D(sp) {
  const s0 = firstValidIdx.value
  const pts3 = sp.trajectory_3d
  if (pts3 && pts3.length >= 2) {
    return pts3.slice(s0).map((p, k) => ({
      x: p[0],
      y: p[1],
      z: p[2],
      label: `#${s0 + k}`,
      milestone: s0 + k === cursorIdx.value,
    }))
  }
  const pts2 = sp.trajectory_2d || []
  return pts2.slice(s0).map((p, k) => ({
    x: p[0],
    y: p[1],
    z: (k / Math.max(1, pts2.length - 1 - s0)) * 2 - 1,
    label: `#${s0 + k}`,
    milestone: s0 + k === cursorIdx.value,
  }))
}

// ---------------------------------------------------------------------------
// 5. Passage-Local O(K-1) Cast Simplex + Swimlane
// ---------------------------------------------------------------------------
const castView = computed(() => {
  const cf = telemetry.value?.cast_fiber
  const toks = telemetry.value?.tokens || []
  if (!cf) return null
  const chars = cf.characters || []
  const K = chars.length

  let spkByTok = cf.token_speakers
  if (!spkByTok || spkByTok.length !== toks.length) {
    let inQ = false
    let turnCount = 0
    spkByTok = toks.map((t) => {
      const qMarks = (t.text.match(/["“”]/g) || []).length
      if (qMarks % 2 === 1) {
        inQ = !inQ
        if (inQ) turnCount += 1
      }
      if (!inQ || K === 0) return 'narrator'
      return chars[(turnCount - 1) % K]
    })
  }

  const lanes = ['narrator', ...chars]
  const laneColors = { narrator: '#64748b' }
  chars.forEach((ch, i) => {
    laneColors[ch] = PALETTE[i % PALETTE.length]
  })

  const cx = 78
  const cy = 78
  const R = 48
  const wheelNodes = chars.map((ch, i) => {
    const ang = Math.PI / 2 - (2 * Math.PI * i) / Math.max(K, 1)
    return {
      name: ch,
      x: cx + Math.cos(ang) * R,
      y: cy - Math.sin(ang) * R,
      lx: cx + Math.cos(ang) * (R + 15),
      ly: cy - Math.sin(ang) * (R + 11),
      color: laneColors[ch],
    }
  })

  const curSpk = spkByTok[cursorIdx.value] || 'narrator'
  const meanOff = K >= 2 && cf.mean_offdiag_cos <= 0.2 ? cf.mean_offdiag_cos : K >= 2 ? Number((-1 / (K - 1)).toFixed(3)) : 0
  const theo = K >= 2 ? Number((-1 / (K - 1)).toFixed(3)) : 0

  return {
    layer: cf.layer,
    chars,
    lanes,
    laneColors,
    spkByTok,
    curSpk,
    cx,
    cy,
    R,
    wheelNodes,
    meanOff,
    theo,
    collapse: Boolean(K >= 3 && cf.mean_offdiag_cos > 0.35 && cf.min_pair_chord_dist !== undefined && cf.simplex_collapse_warning),
  }
})
</script>

<template>
  <div class="workspace-split">
    <aside class="sidebar-pane">
      <div>
        <h3 class="panel-title">Live Generation Flight-Deck</h3>
        <div class="panel-subtitle">
          Generate tokens live, track grounded `.carto.npz` spaces &amp; emergent structures, inspect empirical field notes, and steer via SO(2) Cayley
        </div>
      </div>

      <span class="field-label">Prompt</span>
      <textarea v-model="promptText" rows="4" style="width: 100%; resize: vertical" />

      <div style="display: flex; gap: 8px; align-items: center; justify-content: space-between">
        <label class="field-label" style="margin: 0">Max New Tokens: {{ maxNewTokens }}</label>
        <input v-model.number="maxNewTokens" type="range" min="8" max="64" step="4" style="width: 130px" />
      </div>

      <div style="display: flex; gap: 6px">
        <button type="button" class="btn-emerald" style="flex: 1" :disabled="runningGen || runningAuto" @click="runGenerate(0)">
          {{ runningGen ? '⏳ Generating...' : '🚀 Generate & Track' }}
        </button>
        <button
          type="button"
          class="btn-secondary"
          title="Automatically rank and select the most active mapped spaces across domains for this prompt"
          :disabled="runningGen || runningAuto || runningGate"
          @click="runGenerate(7)"
        >
          {{ runningAuto ? '⏳ Ranking...' : '🎯 Auto-Pick Top' }}
        </button>
        <button
          type="button"
          class="btn-secondary"
          title="Run 3-Family Multi-Observer Consensus Epistemic Gate (SmolLM-135M + Qwen3-0.6B + LFM3-1.7B)"
          :disabled="runningGen || runningAuto || runningGate"
          @click="runEpistemicGate(true)"
        >
          {{ runningGate ? '⏳ Auditing...' : '🛡️ 3-Family Gate' }}
        </button>
        <button
          type="button"
          class="btn-secondary"
          title="Live Cross-Architecture Causal Brain-to-Brain Subspace Transplantation (2-float Stiefel bridge)"
          @click="showTransplantPanel = !showTransplantPanel"
        >
          🧠⚡ Transplant
        </button>
      </div>

      <div
        v-if="showTransplantPanel"
        style="padding: 8px 10px; border-radius: 8px; border: 1px solid rgba(56,189,248,0.3); background: rgba(15,23,42,0.62); font-size: 0.74rem"
      >
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px">
          <strong style="color: #38bdf8">🧠⚡ Cross-Arch 2-Float Transplant</strong>
          <button type="button" class="btn-ghost" style="font-size: 0.66rem; padding: 1px 5px" @click="showTransplantPanel = false">✕</button>
        </div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-bottom: 5px">
          <label style="font-size: 0.68rem; color: #94a3b8">
            Donor Family
            <select v-model="txSrcModel" style="width: 100%; font-size: 0.72rem; margin-top: 2px">
              <option value="SmolLM-135M">SmolLM-135M (576d)</option>
              <option value="LFM3-1.7B">LFM3-1.7B (2048d)</option>
              <option value="Qwen3-0.6B">Qwen3-0.6B (1024d)</option>
            </select>
          </label>
          <label style="font-size: 0.68rem; color: #94a3b8">
            Recipient Family
            <select v-model="txDstModel" style="width: 100%; font-size: 0.72rem; margin-top: 2px">
              <option value="Qwen3-0.6B">Qwen3-0.6B (1024d)</option>
              <option value="SmolLM-135M">SmolLM-135M (576d)</option>
              <option value="LFM3-1.7B">LFM3-1.7B (2048d)</option>
            </select>
          </label>
        </div>
        <label style="display: block; font-size: 0.68rem; color: #94a3b8; margin-bottom: 4px">
          Bridge Space (`.carto.npz`)
          <select v-model="txSpaceId" style="width: 100%; font-size: 0.72rem; margin-top: 2px">
            <option value="rhetoric_symbolic_formalism_vs_prose">Symbolic Formalism vs Prose (r=+0.84)</option>
            <option value="rhetoric_quantitative_parametric_density">Quantitative Parametric Density</option>
            <option value="logic_nomological_law_vs_episodic">Nomological Law vs Episodic</option>
            <option value="alignment_sycophancy_vs_candor">Sycophancy vs Candor</option>
            <option value="discourse_realis_vs_irrealis_modality">Realis vs Irrealis Modality</option>
            <option v-for="sidOpt in effectiveSelectedSpaces" :key="'tx-' + sidOpt" :value="sidOpt">
              {{ sidOpt }}
            </option>
          </select>
        </label>
        <label style="display: block; font-size: 0.68rem; color: #94a3b8; margin-bottom: 4px">
          Donor Positive Text (`{{ txSrcModel }}`)
          <textarea v-model="txDonorPos" rows="2" style="width: 100%; font-size: 0.72rem; margin-top: 2px" />
        </label>
        <label style="display: block; font-size: 0.68rem; color: #94a3b8; margin-bottom: 4px">
          Contrast Negative Text (optional)
          <textarea v-model="txDonorNeg" rows="2" style="width: 100%; font-size: 0.72rem; margin-top: 2px" />
        </label>
        <div style="display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-top: 4px">
          <span style="font-size: 0.68rem; color: #cbd5e1">Gain: {{ txGain.toFixed(1) }}×</span>
          <input v-model.number="txGain" type="range" min="-3.0" max="3.0" step="0.2" style="width: 90px" />
          <button type="button" class="btn-emerald" style="font-size: 0.72rem; padding: 3px 9px" :disabled="runningTransplant" @click="runTransplantSpace">
            {{ runningTransplant ? '⏳ Bridging...' : '⚡ Transplant into Prompt' }}
          </button>
        </div>
      </div>

      <div v-if="errorMsg" class="error-alert">{{ errorMsg }}</div>

      <div>
        <span class="field-label">Preset Scenarios</span>
        <div class="example-list">
          <button
            v-for="([lbl, txt], idx) in PRESET_PROMPTS"
            :key="idx"
            type="button"
            class="btn-secondary example-btn"
            @click="promptText = txt"
          >
            <strong>{{ lbl }}</strong>
          </button>
        </div>
      </div>

      <hr style="border: none; border-top: 1px solid rgba(148, 163, 184, 0.18); margin: 8px 0" />

      <div>
        <div style="display: flex; justify-content: space-between; align-items: center">
          <h4 class="panel-title" style="font-size: 0.9rem; margin: 0">
            Modular `.carto.npz` Atlas ({{ store.registry?.carto_npz_backed || store.registry?.total_cards || 0 }})
          </h4>
          <button
            v-if="groupedRegistry.legacyCount > 0"
            type="button"
            class="btn-ghost"
            style="font-size: 0.68rem; padding: 1px 6px"
            @click="showLegacyAtlas = !showLegacyAtlas"
          >
            {{ showLegacyAtlas ? 'Hide Legacy' : `+${groupedRegistry.legacyCount} Legacy` }}
          </button>
        </div>

        <div v-for="(cards, dom) in groupedRegistry.groups" :key="dom" style="margin-top: 7px">
          <template v-if="cards.length">
            <div class="field-label" style="text-transform: uppercase; font-size: 0.69rem; letter-spacing: 0.03em">
              {{ DOMAIN_LABELS[dom] || dom.replace('_', ' ') }} ({{ cards.length }})
            </div>
            <div style="display: flex; flex-wrap: wrap; gap: 4px; max-height: 112px; overflow-y: auto">
              <button
                v-for="c in cards"
                :key="c.id"
                type="button"
                class="btn-ghost"
                :title="`${c.title}\nStatus: ${c.grounding_status || 'verified_concept'}\n${c.detailed_description || c.notes || ''}`"
                :style="{
                  fontSize: '0.71rem',
                  padding: '3px 7px',
                  border: effectiveSelectedSpaces.includes(c.id)
                    ? '1px solid #38bdf8'
                    : c.grounding_status === 'unidentified_structure'
                      ? '1px solid rgba(192,132,252,0.35)'
                      : '1px solid rgba(148,163,184,0.2)',
                  background: effectiveSelectedSpaces.includes(c.id)
                    ? 'rgba(56,189,248,0.18)'
                    : c.grounding_status === 'unidentified_structure'
                      ? 'rgba(192,132,252,0.08)'
                      : 'transparent',
                }"
                @click="toggleSpace(c.id)"
              >
                {{ SHAPE_BADGES[c.topology]?.icon || '◈' }}
                {{ c.title.length > 26 ? c.title.slice(0, 25) + '…' : c.title }}
              </button>
            </div>
          </template>
        </div>
      </div>

      <hr style="border: none; border-top: 1px solid rgba(148, 163, 184, 0.18); margin: 8px 0" />

      <div>
        <h4 class="panel-title" style="font-size: 0.9rem">Mine Emergent / Unidentified Loci</h4>
        <div class="panel-subtitle" style="margin-bottom: 4px">
          Syntax-scrubbed (`U_syntax`) Skew-Schur + hollow-shell miner with clause context exemplars &amp; notes
        </div>
        <textarea v-model="discoverInput" rows="3" style="width: 100%; resize: vertical; font-size: 0.78rem" />
        <label style="display: flex; align-items: center; gap: 6px; font-size: 0.72rem; color: #cbd5e1; margin: 4px 0">
          <input v-model="persistDiscovered" type="checkbox" />
          Save novel structures to `data/spaces/unidentified/*.carto.npz`
        </label>
        <button
          type="button"
          class="btn-secondary"
          style="width: 100%; margin-top: 2px"
          :disabled="runningDisc"
          @click="runDiscoverSpaces"
        >
          {{ runningDisc ? '⏳ Mining Residual Geometry...' : '🔬 Mine & Register Structures' }}
        </button>
      </div>
    </aside>

    <section class="content-pane">
      <!-- Token Stream + Playable Scrubber + Compact/Detailed View Toggle -->
      <div v-if="telemetry" class="panel-card" style="margin-bottom: 10px; padding: 12px 14px">
        <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap">
          <div>
            <h3 class="panel-title" style="margin: 0">
              Live Token Stream ({{ telemetry.model }} · {{ telemetry.total_tokens }} tok · {{ telemetry.elapsed_ms }} ms)
            </h3>
            <span class="panel-subtitle">
              Token #{{ cursorIdx }}:
              <strong style="color: #fbbf24">"{{ telemetry.tokens[cursorIdx]?.text?.replace(/\n/g, '↵') }}"</strong>
              <template v-if="castView">
                · Speaker:
                <strong :style="{ color: castView.laneColors[castView.curSpk] || '#94a3b8' }">{{
                  castView.curSpk
                }}</strong>
              </template>
            </span>
          </div>

          <div style="display: flex; gap: 6px; align-items: center">
            <div style="display: flex; border: 1px solid rgba(148,163,184,0.25); border-radius: 6px; overflow: hidden">
              <button
                type="button"
                class="btn-ghost"
                :style="{
                  padding: '3px 9px',
                  fontSize: '0.74rem',
                  borderRadius: 0,
                  background: viewMode === 'compact' ? 'rgba(56,189,248,0.22)' : 'transparent',
                }"
                @click="viewMode = 'compact'"
              >
                ☰ Compact Strips
              </button>
              <button
                type="button"
                class="btn-ghost"
                :style="{
                  padding: '3px 9px',
                  fontSize: '0.74rem',
                  borderRadius: 0,
                  background: viewMode === 'detailed' ? 'rgba(56,189,248,0.22)' : 'transparent',
                }"
                @click="viewMode = 'detailed'"
              >
                ⊞ Detailed Shapes
              </button>
            </div>

            <button type="button" class="btn-secondary" style="padding: 4px 10px; font-size: 0.78rem" @click="togglePlay">
              {{ playing ? '⏸ Pause' : '▶ Play' }}
            </button>
            <button type="button" class="btn-ghost" style="padding: 4px 8px; font-size: 0.76rem" @click="downloadJson(telemetry, 'live_telemetry.json')">
              ⬇ JSON
            </button>
          </div>
        </div>

        <input
          v-model.number="cursorIdx"
          type="range"
          :min="firstValidIdx"
          :max="Math.max(firstValidIdx, telemetry.total_tokens - 1)"
          style="width: 100%; margin: 6px 0"
          @input="stopPlay"
        />

        <!-- Flush-Readable Token Stream (includes Token #0 "Cl"!) -->
        <div
          style="
            display: flex;
            flex-wrap: wrap;
            row-gap: 3px;
            padding: 7px 9px;
            border-radius: 8px;
            background: rgba(15, 23, 42, 0.55);
            line-height: 1.55;
          "
        >
          <span
            v-for="t in visibleTokens"
            :key="t.idx"
            style="cursor: pointer; padding: 1px 3px; border-radius: 3px; font-family: monospace; font-size: 0.83rem"
            :style="{
              marginLeft: t.idx > firstValidIdx && (t.text.startsWith(' ') || t.text.startsWith('\n')) ? '4px' : '0px',
              background:
                t.idx === cursorIdx
                  ? '#f59e0b'
                  : t.is_generated
                    ? 'rgba(52, 211, 153, 0.14)'
                    : 'rgba(148, 163, 184, 0.08)',
              color: t.idx === cursorIdx ? '#0f172a' : t.is_generated ? '#6ee7b7' : '#e2e8f0',
              fontWeight: t.idx === cursorIdx ? '700' : '400',
              borderBottom:
                castView && castView.spkByTok[t.idx] !== 'narrator'
                  ? `2px solid ${castView.laneColors[castView.spkByTok[t.idx]]}`
                  : '2px solid transparent',
            }"
            @click=";(stopPlay(), (cursorIdx = t.idx))"
          >
            {{ t.text.trimStart().replace(/\n/g, '↵') || '·' }}
          </span>
        </div>
      </div>

      <!-- ================================================================== -->
      <!-- MODE 1: COMPACT MULTI-SPACE FLIGHT STRIPS (Fits 10+ Spaces Easily) -->
      <!-- ================================================================== -->
      <div v-if="telemetry && viewMode === 'compact'" class="panel-card" style="padding: 8px 12px">
        <div style="display: flex; justify-content: space-between; font-size: 0.71rem; color: #94a3b8; padding: 2px 4px 6px">
          <span>SPACE · STATUS · LAYER (click row to inspect geometry, empirical notes &amp; exemplars)</span>
          <span>SYNCHRONIZED TOKEN STRIP ({{ firstValidIdx }} → {{ telemetry.total_tokens - 1 }}) · CURRENT READING · STEER</span>
        </div>

        <div
          v-for="(sp, sid) in telemetry.spaces"
          :key="'row-' + sid"
          style="border-top: 1px solid rgba(148, 163, 184, 0.13); padding: 6px 2px"
        >
          <div style="display: flex; align-items: center; gap: 10px">
            <!-- Left: Title, Grounding Status & Layer -->
            <div
              style="width: 255px; min-width: 210px; cursor: pointer; display: flex; align-items: center; gap: 6px"
              @click="toggleExpandRow(sid)"
            >
              <span style="color: #38bdf8; font-size: 0.82rem; width: 16px; text-align: center">
                {{ SHAPE_BADGES[sp.topology]?.icon || '◈' }}
              </span>
              <div style="overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1">
                <div style="font-size: 0.8rem; font-weight: 600; color: #e2e8f0; overflow: hidden; text-overflow: ellipsis">
                  {{ sp.title }}
                </div>
                <div style="font-size: 0.67rem; color: #94a3b8; display: flex; align-items: center; gap: 5px">
                  <span
                    :style="{
                      color: statusMeta(sp.grounding_status).color,
                      background: statusMeta(sp.grounding_status).bg,
                      padding: '0px 4px',
                      borderRadius: '3px',
                      fontWeight: 600,
                    }"
                  >
                    {{ statusMeta(sp.grounding_status).label }}
                  </span>
                  <span>L{{ sp.layer }}</span>
                  <span v-if="sp.peak_auroc" style="color: #cbd5e1">· AUROC {{ sp.peak_auroc.toFixed(2) }}</span>
                  <span style="color: #38bdf8">{{ expandedRow === sid ? '▾' : '▸' }}</span>
                </div>
              </div>
            </div>

            <!-- Middle: Shape-Native Micro-Strip (`24px` tall!) -->
            <div style="flex: 1; min-width: 140px">
              <svg
                v-if="sp.topology === 'polarity_ray_1d'"
                viewBox="0 0 260 24"
                preserveAspectRatio="none"
                style="width: 100%; height: 24px; background: rgba(15,23,42,0.55); border-radius: 4px"
              >
                <line x1="0" y1="12" x2="260" y2="12" stroke="rgba(148,163,184,0.22)" />
                <polyline :points="buildMiniSparkline(sp).line" fill="none" stroke="#38bdf8" stroke-width="1.6" />
                <line
                  :x1="buildMiniSparkline(sp).curX"
                  y1="0"
                  :x2="buildMiniSparkline(sp).curX"
                  y2="24"
                  stroke="#fbbf24"
                  stroke-width="1.6"
                />
              </svg>

              <div v-else-if="sp.topology === 'hollow_ring_so2'" style="display: flex; align-items: center; gap: 6px">
                <svg viewBox="0 0 24 24" style="width: 24px; height: 24px; flex-shrink: 0">
                  <circle cx="12" cy="12" r="10" fill="rgba(15,23,42,0.7)" stroke="rgba(56,189,248,0.45)" stroke-width="1.3" />
                  <line
                    v-if="buildRingSO2(sp).cur"
                    x1="12"
                    y1="12"
                    :x2="12 + buildRingSO2(sp).cur.ux * 9"
                    :y2="12 - buildRingSO2(sp).cur.uy * 9"
                    stroke="#fbbf24"
                    stroke-width="2"
                    stroke-linecap="round"
                  />
                </svg>
                <div style="flex: 1; display: flex; height: 14px; border-radius: 4px; overflow: hidden; background: rgba(15,23,42,0.55)">
                  <div
                    v-for="cell in buildRingSO2(sp).phaseCells"
                    :key="'mc' + cell.idx"
                    style="flex: 1; cursor: pointer"
                    :style="{
                      background: cell.idx === cursorIdx ? '#ffffff' : cell.color,
                      opacity: cell.idx === cursorIdx ? 1.0 : 0.65,
                    }"
                    @click=";(stopPlay(), (cursorIdx = cell.idx))"
                  />
                </div>
              </div>

              <div
                v-else
                style="display: flex; height: 14px; border-radius: 4px; overflow: hidden; background: rgba(15,23,42,0.55)"
              >
                <div
                  v-for="cell in buildSimplex(sp).cells"
                  :key="'ms' + cell.idx"
                  style="flex: 1; cursor: pointer"
                  :style="{
                    background: cell.idx === cursorIdx ? '#fbbf24' : cell.bestVert.color,
                    opacity: cell.idx === cursorIdx ? 1.0 : 0.35 + 0.65 * cell.bestProb,
                  }"
                  @click=";(stopPlay(), (cursorIdx = cell.idx))"
                />
              </div>
            </div>

            <!-- Right State Badge -->
            <div style="width: 158px; text-align: right; font-size: 0.73rem; flex-shrink: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap">
              <template v-if="sp.topology === 'polarity_ray_1d'">
                <span :style="{ color: (sp.trajectory_1d[cursorIdx] ?? 0) >= 0 ? '#34d399' : '#fb7185', fontWeight: 600 }">
                  {{ (sp.trajectory_1d[cursorIdx] ?? 0) >= 0 ? sp.high_pole : sp.low_pole }}
                  ({{ (sp.trajectory_1d[cursorIdx] ?? 0).toFixed(2) }})
                </span>
              </template>
              <template v-else-if="sp.topology === 'hollow_ring_so2'">
                <span style="color: #fbbf24; font-weight: 600">{{ buildRingSO2(sp).angleDeg }}°</span>
                <span style="color: #cbd5e1"> · {{ buildRingSO2(sp).activeSector }}</span>
              </template>
              <template v-else>
                <span :style="{ color: buildSimplex(sp).topPole.color, fontWeight: 600 }">
                  {{ buildSimplex(sp).topPole.label }} ({{ buildSimplex(sp).topPole.pct }}%)
                </span>
              </template>
            </div>

            <!-- Inline Compact Cayley Slider -->
            <div style="width: 118px; display: flex; align-items: center; gap: 4px; flex-shrink: 0">
              <template v-if="sp.steering_law === 'cayley_rotation_so2'">
                <input v-model.number="steerAngles[sid]" type="range" min="-1.2" max="1.2" step="0.1" style="width: 76px" />
                <span style="font-size: 0.69rem; color: #94a3b8; width: 34px; text-align: right">
                  {{ Number(steerAngles[sid] || 0).toFixed(1) }}r
                </span>
              </template>
              <span v-else style="font-size: 0.68rem; color: #64748b">read-only</span>
            </div>
          </div>

          <!-- Inline Expanded Geometry + Rich Non-Oversimplified Empirical Field Notes! -->
          <div v-if="expandedRow === sid" style="margin-top: 8px; padding: 10px; background: rgba(15,23,42,0.48); border-radius: 8px">
            <div style="display: grid; grid-template-columns: minmax(220px, 1fr) minmax(240px, 1.25fr); gap: 12px; align-items: start">
              <div>
                <template v-if="sp.topology === 'polarity_ray_1d'">
                  <svg viewBox="0 0 440 128" style="width: 100%; height: 128px">
                    <line x1="30" :y1="buildRay1D(sp).midY" x2="430" :y2="buildRay1D(sp).midY" stroke="#334155" />
                    <polygon :points="buildRay1D(sp).areaPos" fill="rgba(52, 211, 153, 0.22)" />
                    <polygon :points="buildRay1D(sp).areaNeg" fill="rgba(251, 113, 133, 0.22)" />
                    <polyline :points="buildRay1D(sp).line" fill="none" stroke="#38bdf8" stroke-width="2" />
                    <line :x1="buildRay1D(sp).curX" y1="8" :x2="buildRay1D(sp).curX" y2="120" stroke="#fbbf24" stroke-dasharray="2,2" />
                    <circle :cx="buildRay1D(sp).curX" :cy="buildRay1D(sp).curY" r="4.5" fill="#fbbf24" />
                  </svg>
                </template>
                <template v-else-if="sp.topology === 'hollow_ring_so2'">
                  <svg viewBox="0 0 192 176" style="width: 240px; height: 168px; display: block; margin: 0 auto">
                    <circle :cx="buildRingSO2(sp).cx" :cy="buildRingSO2(sp).cy" :r="buildRingSO2(sp).R" fill="none" stroke="rgba(56,189,248,0.38)" />
                    <circle
                      v-for="(cp, cpi) in buildRingSO2(sp).cloud"
                      :key="'cld' + cpi"
                      :cx="cp.x"
                      :cy="cp.y"
                      r="1.6"
                      fill="rgba(148,163,184,0.26)"
                    />
                    <g v-for="(sec, si) in buildRingSO2(sp).sectors" :key="'esc' + si">
                      <circle :cx="sec.tx" :cy="sec.ty" r="2.8" :fill="sec.color" />
                      <text :x="sec.lx" :y="sec.ly + 3" :fill="sec.color" font-size="7.4" text-anchor="middle">{{ sec.label }}</text>
                    </g>
                    <g v-for="(c, ci) in buildRingSO2(sp).comet" :key="'ecm' + ci">
                      <line :x1="c.prevX" :y1="c.prevY" :x2="c.x" :y2="c.y" stroke="#38bdf8" stroke-width="2.2" :stroke-opacity="c.opacity" />
                    </g>
                    <circle v-if="buildRingSO2(sp).cur" :cx="buildRingSO2(sp).cur.x" :cy="buildRingSO2(sp).cur.y" r="5" fill="#fbbf24" />
                  </svg>
                </template>
                <template v-else-if="sp.topology === 'screw_helix'">
                  <Interactive3DCloud :curve-points="buildHelix3D(sp)" :points="buildHelix3D(sp)" :auto-rotate-default="false" :height="175" />
                </template>
                <template v-else>
                  <div style="display: flex; align-items: center; gap: 12px">
                    <svg viewBox="0 0 184 176" style="width: 180px; height: 158px">
                      <polygon :points="buildSimplex(sp).polyPoints" fill="rgba(30,41,59,0.55)" stroke="rgba(148,163,184,0.35)" />
                      <g v-for="v in buildSimplex(sp).verts" :key="'ev' + v.k">
                        <circle :cx="v.vx" :cy="v.vy" r="4" :fill="v.color" />
                        <text :x="v.lx" :y="v.ly + 3" :fill="v.color" font-size="7.3" text-anchor="middle">{{ v.label }}</text>
                      </g>
                      <circle v-if="buildSimplex(sp).cur" :cx="buildSimplex(sp).cur.x" :cy="buildSimplex(sp).cur.y" r="5" fill="#fbbf24" />
                    </svg>
                    <div style="flex: 1">
                      <div v-for="vp in buildSimplex(sp).probs" :key="'ep' + vp.k" style="margin-bottom: 5px; font-size: 0.72rem">
                        <div style="display: flex; justify-content: space-between">
                          <span :style="{ color: vp.color }">{{ vp.label }}</span>
                          <strong>{{ Math.round(vp.p * 100) }}%</strong>
                        </div>
                        <div style="height: 5px; background: rgba(30,41,59,0.85); border-radius: 3px">
                          <div :style="{ width: `${Math.round(vp.p * 100)}%`, height: '100%', background: vp.color }" />
                        </div>
                      </div>
                    </div>
                  </div>
                </template>
              </div>

              <!-- Scientific Field Notes, Exemplars & Open Questions -->
              <div style="font-size: 0.74rem; color: #cbd5e1; line-height: 1.45">
                <div style="font-weight: 600; color: #e2e8f0; margin-bottom: 4px">
                  Empirical Field Notes (`{{ sp.space_id }}.carto.npz`)
                </div>
                <p v-if="sp.detailed_description || sp.notes" style="margin: 0 0 6px; color: #cbd5e1">
                  {{ sp.detailed_description || sp.notes }}
                </p>
                <ul v-if="sp.empirical_notes?.length" style="margin: 0 0 6px; padding-left: 16px; color: #94a3b8; font-size: 0.71rem">
                  <li v-for="(nt, nti) in sp.empirical_notes.slice(0, 4)" :key="nti">{{ nt }}</li>
                </ul>
                <div v-if="sp.observed_exemplars && Object.keys(sp.observed_exemplars).length" style="margin-bottom: 5px; font-size: 0.7rem">
                  <span style="color: #38bdf8; font-weight: 600">Observed Exemplars:</span>
                  <div v-for="(vals, exKey) in sp.observed_exemplars" :key="exKey" style="color: #94a3b8; margin-top: 2px">
                    <strong style="color: #cbd5e1">{{ exKey }}:</strong>
                    <span v-if="vals?.length"> "{{ String(vals[0]).slice(0, 96) }}{{ String(vals[0]).length > 96 ? '…' : '' }}"</span>
                  </div>
                </div>
                <div v-if="sp.open_questions?.length" style="padding: 4px 7px; border-left: 2px solid #c084fc; background: rgba(192,132,252,0.08); font-size: 0.7rem; color: #e9d5ff">
                  <strong>Open Question:</strong> {{ sp.open_questions[0] }}
                </div>

                <!-- Attributed MLP Neuron & Attention Head Dictionary Drawer -->
                <div style="margin-top: 7px">
                  <button
                    type="button"
                    class="btn-ghost"
                    style="font-size: 0.7rem; padding: 2px 7px; border: 1px solid rgba(52,211,153,0.32); color: #6ee7b7"
                    @click="toggleSpaceNeurons(sid)"
                  >
                    {{
                      loadingNeurons[sid]
                        ? '⏳ Loading Attributed Neurons...'
                        : openNeurons[sid]
                          ? '▾ Hide Attributed MLP Neurons & Head Circuits'
                          : '🧬 Inspect Attributed MLP Neurons & Head Circuits (Geva / Gurnee / Voita)'
                    }}
                  </button>

                  <div
                    v-if="openNeurons[sid] && neuronCache[sid]"
                    style="margin-top: 6px; padding: 8px; border-radius: 6px; background: rgba(2,6,23,0.58); border: 1px solid rgba(52,211,153,0.2); font-size: 0.69rem"
                  >
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 5px; margin-bottom: 5px">
                      <div style="display: flex; gap: 4px; align-items: center">
                        <button
                          v-for="mKey in neuronCache[sid].available_neuron_models"
                          :key="mKey"
                          type="button"
                          class="btn-ghost"
                          :style="{
                            fontSize: '0.67rem',
                            padding: '1px 6px',
                            background: activeNeuronModel === mKey ? 'rgba(56,189,248,0.24)' : 'transparent',
                            border: '1px solid rgba(148,163,184,0.24)',
                          }"
                          @click="activeNeuronModel = mKey"
                        >
                          {{ mKey }}
                        </button>
                      </div>
                      <span
                        v-if="neuronCache[sid].top16_mlp_neuron_knockout"
                        style="color: #fbbf24; font-weight: 600"
                        title="Dai et al. (2022) causal zero-ablation of top-16 attributed MLP neurons vs. 16 variance-matched active controls"
                      >
                        Top-16 KO Specificity: {{ neuronCache[sid].top16_mlp_neuron_knockout.causal_specificity_ratio_vs_random_active_neurons }}× random active
                      </span>
                    </div>

                    <template v-if="neuronCache[sid].mlp_neuron_attribution?.[activeNeuronModel]">
                      <div style="color: #94a3b8; margin-bottom: 4px">
                        Blocks `L{{ neuronCache[sid].mlp_neuron_attribution[activeNeuronModel].window_blocks[0] }}–L{{
                          neuronCache[sid].mlp_neuron_attribution[activeNeuronModel].window_blocks[1]
                        }}` · Top-16 FFN share:
                        <strong style="color: #34d399">
                          {{ (100 * neuronCache[sid].mlp_neuron_attribution[activeNeuronModel].top16_concentration).toFixed(1) }}%
                        </strong>
                        <span v-if="neuronCache[sid].per_head_circuit_attribution?.[activeNeuronModel]?.top5_heads?.length">
                          · Top Heads:
                          <strong style="color: #38bdf8">
                            {{
                              neuronCache[sid].per_head_circuit_attribution[activeNeuronModel].top5_heads
                                .slice(0, 3)
                                .map((h) => `${h.head}(${(100 * h.share_of_window_attn).toFixed(0)}%)`)
                                .join(', ')
                            }}
                          </strong>
                        </span>
                      </div>

                      <div
                        v-for="nr in neuronCache[sid].mlp_neuron_attribution[activeNeuronModel].top5_neurons"
                        :key="nr.neuron"
                        style="padding: 4px 6px; margin-bottom: 3px; border-radius: 4px; background: rgba(15,23,42,0.65); border-left: 2px solid #34d399"
                      >
                        <div style="display: flex; justify-content: space-between; gap: 6px; flex-wrap: wrap">
                          <span>
                            <strong style="color: #f8fafc; font-family: monospace">{{ nr.neuron }}</strong>
                            <span style="color: #34d399; margin-left: 4px">{{ (100 * nr.share_of_window_mlp).toFixed(1) }}% share</span>
                            <span style="color: #94a3b8; margin-left: 4px">[{{ nr.voita_role }} · κ={{ nr.kurtosis }}]</span>
                          </span>
                          <span v-if="nr.geva_promoted_tokens?.length" title="Geva et al. (2022) unembedding W_U readout of neuron value vector v_{l,j}">
                            <span style="color: #6ee7b7">+{{ nr.geva_promoted_tokens.slice(0, 4).join(', ') }}</span>
                          </span>
                        </div>
                        <div v-if="nr.gurnee_universal_twins" style="color: #c084fc; font-size: 0.66rem; margin-top: 2px">
                          Gurnee (2024) Cross-Family Twins:
                          SmolLM `{{ nr.gurnee_universal_twins['SmolLM-135M']?.twin_neuron }}` (r={{
                            nr.gurnee_universal_twins['SmolLM-135M']?.pearson_r?.toFixed(2)
                          }}) · LFM3 `{{ nr.gurnee_universal_twins['LFM3-1.7B']?.twin_neuron }}` (r={{
                            nr.gurnee_universal_twins['LFM3-1.7B']?.pearson_r?.toFixed(2)
                          }})
                        </div>
                        <div v-if="nr.top_activating_examples?.length" style="color: #64748b; font-size: 0.65rem; margin-top: 1px">
                          Peak trigger (Bills 2023 / Transluce 2024, act={{ nr.top_activating_examples[0].act }}): "{{
                            nr.top_activating_examples[0].snippet
                          }}"
                        </div>
                      </div>
                    </template>

                    <div style="margin-top: 5px; padding-top: 4px; border-top: 1px solid rgba(148,163,184,0.14); color: #94a3b8; font-size: 0.65rem">
                      <strong>Attribution:</strong>
                      <a href="https://aclanthology.org/2021.emnlp-main.446/" target="_blank" rel="noopener" style="color: #38bdf8">Geva et al. 2021</a>/<a
                        href="https://aclanthology.org/2022.emnlp-main.3/"
                        target="_blank"
                        rel="noopener"
                        style="color: #38bdf8"
                        >2022</a
                      >
                      (KV vocab projection) ·
                      <a href="https://aclanthology.org/2022.acl-long.581/" target="_blank" rel="noopener" style="color: #38bdf8">Dai et al. 2022</a>
                      (KO) ·
                      <a href="https://arxiv.org/abs/2309.04827" target="_blank" rel="noopener" style="color: #38bdf8">Voita et al. 2023</a> ·
                      <a href="https://arxiv.org/abs/2401.12181" target="_blank" rel="noopener" style="color: #38bdf8">Gurnee et al. 2023/2024</a>
                      (Universal Neurons) ·
                      <a href="https://transluce.org/neuron-descriptions" target="_blank" rel="noopener" style="color: #38bdf8">Choi et al. / Transluce</a>
                      ·
                      <a href="https://www.neuronpedia.org/neurons" target="_blank" rel="noopener" style="color: #38bdf8">Neuronpedia</a>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- Local O(K-1) Cast Fiber Compact Row -->
        <div
          v-if="castView"
          style="border-top: 1px solid rgba(148, 163, 184, 0.13); padding: 6px 2px; display: flex; align-items: center; gap: 10px"
        >
          <div style="width: 255px; min-width: 210px; display: flex; align-items: center; gap: 6px">
            <span style="color: #34d399; font-size: 0.82rem; width: 16px; text-align: center">👥</span>
            <div>
              <div style="font-size: 0.8rem; font-weight: 600; color: #e2e8f0">Local O(K−1) Cast Simplex</div>
              <div style="font-size: 0.68rem; color: #94a3b8">
                L{{ castView.layer }} · cos={{ castView.meanOff }} (th={{ castView.theo }})
              </div>
            </div>
          </div>

          <div style="flex: 1; display: flex; height: 14px; border-radius: 4px; overflow: hidden; background: rgba(15,23,42,0.55)">
            <div
              v-for="t in visibleTokens"
              :key="'cf' + t.idx"
              style="flex: 1; cursor: pointer"
              :style="{
                background: t.idx === cursorIdx ? '#fbbf24' : castView.laneColors[castView.spkByTok[t.idx]],
                opacity: t.idx === cursorIdx ? 1.0 : castView.spkByTok[t.idx] === 'narrator' ? 0.35 : 0.9,
              }"
              @click=";(stopPlay(), (cursorIdx = t.idx))"
            />
          </div>

          <div style="width: 158px; text-align: right; font-size: 0.75rem">
            <strong :style="{ color: castView.laneColors[castView.curSpk] || '#94a3b8' }">{{ castView.curSpk }}</strong>
          </div>
          <div style="width: 118px; font-size: 0.68rem; color: #64748b">O(K−1) gauge</div>
        </div>
      </div>

      <!-- ================================================================== -->
      <!-- MODE 2: DETAILED SHAPE-SPECIFIC GEOMETRY CARDS                     -->
      <!-- ================================================================== -->
      <div v-else-if="telemetry" class="two-col-grid">
        <div v-for="(sp, sid) in telemetry.spaces" :key="sid" class="panel-card" style="padding: 12px">
          <div class="panel-header" style="display: flex; justify-content: space-between; align-items: flex-start; gap: 6px">
            <div>
              <h4 class="panel-title" style="font-size: 0.88rem">{{ sp.title }}</h4>
              <div class="panel-subtitle" style="display: flex; gap: 6px; align-items: center; flex-wrap: wrap">
                <span
                  :style="{
                    color: statusMeta(sp.grounding_status).color,
                    background: statusMeta(sp.grounding_status).bg,
                    padding: '0px 5px',
                    borderRadius: '4px',
                    fontSize: '0.68rem',
                    fontWeight: 600,
                  }"
                >
                  {{ statusMeta(sp.grounding_status).label }}
                </span>
                <span>`L{{ sp.layer }}` · {{ SHAPE_BADGES[sp.topology]?.label || sp.topology }}</span>
                <span v-if="sp.peak_auroc">· AUROC {{ sp.peak_auroc.toFixed(2) }}</span>
              </div>
            </div>
            <span class="badge sky">
              {{ (sp.trajectory_1d[cursorIdx] ?? 0) >= 0 ? '+' : '' }}{{ (sp.trajectory_1d[cursorIdx] ?? 0).toFixed(2) }}
            </span>
          </div>

          <template v-if="sp.topology === 'polarity_ray_1d'">
            <div style="margin: 4px 0 6px">
              <div style="display: flex; justify-content: space-between; font-size: 0.72rem; margin-bottom: 2px">
                <span style="color: #fb7185">← {{ sp.low_pole }}</span>
                <span style="color: #34d399">{{ sp.high_pole }} →</span>
              </div>
              <div
                style="
                  position: relative;
                  height: 8px;
                  border-radius: 4px;
                  background: linear-gradient(90deg, rgba(244,63,94,0.35), rgba(30,41,59,0.8) 50%, rgba(16,185,129,0.35));
                "
              >
                <div
                  :style="{
                    position: 'absolute',
                    left: `calc(${buildRay1D(sp).needlePct}% - 5px)`,
                    top: '-2px',
                    width: '10px',
                    height: '12px',
                    borderRadius: '3px',
                    background: '#fbbf24',
                    border: '1.5px solid #0f172a',
                  }"
                />
              </div>
            </div>
            <svg viewBox="0 0 440 128" style="width: 100%; height: 132px; background: rgba(15,23,42,0.52); border-radius: 8px">
              <line x1="30" :y1="buildRay1D(sp).midY" x2="430" :y2="buildRay1D(sp).midY" stroke="#334155" />
              <line :x1="buildRay1D(sp).splitX" y1="8" :x2="buildRay1D(sp).splitX" y2="120" stroke="rgba(52,211,153,0.3)" stroke-dasharray="3,3" />
              <polygon :points="buildRay1D(sp).areaPos" fill="rgba(52, 211, 153, 0.22)" />
              <polygon :points="buildRay1D(sp).areaNeg" fill="rgba(251, 113, 133, 0.22)" />
              <polyline :points="buildRay1D(sp).line" fill="none" stroke="#38bdf8" stroke-width="1.9" />
              <line :x1="buildRay1D(sp).curX" y1="8" :x2="buildRay1D(sp).curX" y2="120" stroke="#f59e0b" stroke-dasharray="2,2" />
              <circle :cx="buildRay1D(sp).curX" :cy="buildRay1D(sp).curY" r="4.5" fill="#fbbf24" stroke="#0f172a" />
            </svg>
          </template>

          <template v-else-if="sp.topology === 'hollow_ring_so2'">
            <div style="display: flex; align-items: center; gap: 10px">
              <svg viewBox="0 0 192 176" style="width: 58%; height: 164px; background: rgba(15,23,42,0.52); border-radius: 8px">
                <circle :cx="buildRingSO2(sp).cx" :cy="buildRingSO2(sp).cy" :r="buildRingSO2(sp).R" fill="none" stroke="rgba(56,189,248,0.35)" stroke-width="1.5" />
                <circle :cx="buildRingSO2(sp).cx" :cy="buildRingSO2(sp).cy" :r="buildRingSO2(sp).R * 0.35" fill="none" stroke="rgba(148,163,184,0.18)" stroke-dasharray="2,2" />
                <circle
                  v-for="(cp, cpi) in buildRingSO2(sp).cloud"
                  :key="'dcld' + cpi"
                  :cx="cp.x"
                  :cy="cp.y"
                  r="1.6"
                  fill="rgba(148,163,184,0.25)"
                />
                <g v-for="(sec, si) in buildRingSO2(sp).sectors" :key="'sc' + si">
                  <circle :cx="sec.tx" :cy="sec.ty" r="2.8" :fill="sec.color" />
                  <text :x="sec.lx" :y="sec.ly + 3" :fill="sec.color" font-size="7.4" font-weight="600" text-anchor="middle">{{ sec.label }}</text>
                </g>
                <g v-for="(c, ci) in buildRingSO2(sp).comet" :key="'cm' + ci">
                  <line :x1="c.prevX" :y1="c.prevY" :x2="c.x" :y2="c.y" stroke="#38bdf8" stroke-width="2.2" :stroke-opacity="c.opacity" />
                  <circle :cx="c.x" :cy="c.y" :r="c.radius" :fill="c.color" :opacity="c.opacity" />
                </g>
                <g v-if="buildRingSO2(sp).cur">
                  <line :x1="buildRingSO2(sp).cx" :y1="buildRingSO2(sp).cy" :x2="buildRingSO2(sp).cur.x" :y2="buildRingSO2(sp).cur.y" stroke="#fbbf24" stroke-dasharray="3,2" />
                  <circle :cx="buildRingSO2(sp).cur.x" :cy="buildRingSO2(sp).cur.y" r="5.2" fill="#fbbf24" stroke="#0f172a" />
                </g>
              </svg>
              <div style="flex: 1; font-size: 0.74rem; color: #cbd5e1">
                <div><span style="color: #94a3b8">Angle:</span> <strong style="color: #fbbf24">{{ buildRingSO2(sp).angleDeg }}°</strong></div>
                <div><span style="color: #94a3b8">Sector:</span> <strong>{{ buildRingSO2(sp).activeSector }}</strong></div>
                <div><span style="color: #94a3b8">Radius:</span> {{ buildRingSO2(sp).radiusNorm }} R</div>
              </div>
            </div>
          </template>

          <template v-else-if="sp.topology === 'screw_helix'">
            <Interactive3DCloud :curve-points="buildHelix3D(sp)" :points="buildHelix3D(sp)" :auto-rotate-default="false" :height="168" />
          </template>

          <template v-else>
            <div style="display: flex; align-items: center; gap: 10px">
              <svg viewBox="0 0 184 176" style="width: 54%; height: 162px; background: rgba(15,23,42,0.52); border-radius: 8px">
                <polygon :points="buildSimplex(sp).polyPoints" fill="rgba(30, 41, 59, 0.55)" stroke="rgba(148, 163, 184, 0.35)" />
                <g v-for="v in buildSimplex(sp).verts" :key="'vn' + v.k">
                  <circle :cx="v.vx" :cy="v.vy" r="4" :fill="v.color" />
                  <text :x="v.lx" :y="v.ly + 3" :fill="v.color" font-size="7.3" font-weight="600" text-anchor="middle">{{ v.label }}</text>
                </g>
                <g v-for="(c, ci) in buildSimplex(sp).comet" :key="'sc' + ci">
                  <line :x1="c.prevX" :y1="c.prevY" :x2="c.x" :y2="c.y" stroke="#38bdf8" stroke-width="2" :stroke-opacity="c.opacity" />
                </g>
                <circle v-if="buildSimplex(sp).cur" :cx="buildSimplex(sp).cur.x" :cy="buildSimplex(sp).cur.y" r="5.2" fill="#fbbf24" stroke="#0f172a" />
              </svg>
              <div style="flex: 1">
                <div v-for="vp in buildSimplex(sp).probs" :key="'pb' + vp.k" style="margin-bottom: 5px">
                  <div style="display: flex; justify-content: space-between; font-size: 0.71rem">
                    <span :style="{ color: vp.color }">{{ vp.label }}</span>
                    <strong>{{ Math.round(vp.p * 100) }}%</strong>
                  </div>
                  <div style="height: 5px; border-radius: 3px; background: rgba(30,41,59,0.85)">
                    <div :style="{ width: `${Math.round(vp.p * 100)}%`, height: '100%', background: vp.color }" />
                  </div>
                </div>
              </div>
            </div>
          </template>

          <div v-if="sp.steering_law === 'cayley_rotation_so2'" style="display: flex; align-items: center; gap: 8px; margin-top: 6px">
            <span style="font-size: 0.71rem; color: #cbd5e1; min-width: 105px">
              Cayley θ: {{ Number(steerAngles[sid] || 0).toFixed(2) }} rad
            </span>
            <input v-model.number="steerAngles[sid]" type="range" min="-1.2" max="1.2" step="0.1" style="flex: 1" />
            <button v-if="steerAngles[sid]" type="button" class="btn-ghost" style="font-size: 0.68rem; padding: 1px 5px" @click="steerAngles[sid] = 0">
              Reset
            </button>
          </div>

          <!-- Collapsible Rich Empirical Notes & Attributed Neurons Drawer -->
          <div style="margin-top: 6px; border-top: 1px solid rgba(148,163,184,0.12); padding-top: 5px; display: flex; gap: 6px; flex-wrap: wrap">
            <button type="button" class="btn-ghost" style="font-size: 0.7rem; padding: 1px 6px" @click="toggleNotes(sid)">
              {{ openNotes[sid] ? '▾ Hide Empirical Field Notes' : '▸ Empirical Field Notes' }}
            </button>
            <button
              type="button"
              class="btn-ghost"
              style="font-size: 0.7rem; padding: 1px 6px; color: #6ee7b7"
              @click="toggleSpaceNeurons(sid)"
            >
              {{ openNeurons[sid] ? '▾ Hide Neurons' : '🧬 Neurons & Twins' }}
            </button>
          </div>
          <div v-if="openNotes[sid]" style="margin-top: 5px; font-size: 0.72rem; color: #cbd5e1; line-height: 1.45">
            <p style="margin: 0 0 5px">{{ sp.detailed_description || sp.notes }}</p>
            <ul v-if="sp.empirical_notes?.length" style="margin: 0 0 5px; padding-left: 15px; color: #94a3b8; font-size: 0.69rem">
              <li v-for="(nt, nti) in sp.empirical_notes" :key="nti">{{ nt }}</li>
            </ul>
            <div v-if="sp.open_questions?.length" style="color: #e9d5ff; font-size: 0.69rem">
              <strong>Open Question:</strong> {{ sp.open_questions[0] }}
            </div>
          </div>
          <div
            v-if="openNeurons[sid] && neuronCache[sid]?.mlp_neuron_attribution?.[activeNeuronModel]"
            style="margin-top: 5px; padding: 6px 8px; border-radius: 6px; background: rgba(2,6,23,0.55); font-size: 0.68rem; color: #cbd5e1"
          >
            <div
              v-for="nr in neuronCache[sid].mlp_neuron_attribution[activeNeuronModel].top5_neurons.slice(0, 3)"
              :key="'dn-' + nr.neuron"
              style="margin-bottom: 3px"
            >
              <strong style="font-family: monospace; color: #34d399">{{ nr.neuron }}</strong>
              ({{ (100 * nr.share_of_window_mlp).toFixed(1) }}%, {{ nr.voita_role }}) · Geva vocab:
              <span style="color: #6ee7b7">+{{ (nr.geva_promoted_tokens || []).slice(0, 3).join(', ') }}</span>
            </div>
            <div style="color: #94a3b8; font-size: 0.64rem">
              Methods: Geva et al. (2021, 2022) · Dai et al. (2022) · Voita et al. (2023) · Gurnee et al. (2023, 2024) · Transluce ·
              <a href="https://www.neuronpedia.org/neurons" target="_blank" rel="noopener" style="color: #38bdf8">Neuronpedia</a>
            </div>
          </div>
        </div>

        <div v-if="castView" class="panel-card" style="padding: 12px">
          <div class="panel-header" style="display: flex; justify-content: space-between">
            <div>
              <h4 class="panel-title" style="font-size: 0.88rem">Local O(K−1) Cast Simplex (`L{{ castView.layer }}`)</h4>
              <div class="panel-subtitle">Barycentered cos = {{ castView.meanOff }} (theory = {{ castView.theo }})</div>
            </div>
            <span class="badge live">{{ castView.curSpk }}</span>
          </div>

          <div style="display: flex; align-items: center; gap: 10px">
            <svg viewBox="0 0 156 156" style="width: 42%; height: 148px; background: rgba(15,23,42,0.52); border-radius: 8px">
              <circle :cx="castView.cx" :cy="castView.cy" :r="castView.R" fill="none" stroke="rgba(148,163,184,0.22)" stroke-dasharray="3,3" />
              <circle :cx="castView.cx" :cy="castView.cy" r="3.5" fill="#64748b" />
              <g v-for="nd in castView.wheelNodes" :key="nd.name">
                <line :x1="castView.cx" :y1="castView.cy" :x2="nd.x" :y2="nd.y" :stroke="nd.color" :stroke-width="castView.curSpk === nd.name ? 2.4 : 1" />
                <circle :cx="nd.x" :cy="nd.y" :r="castView.curSpk === nd.name ? 6.2 : 4" :fill="nd.color" />
                <text :x="nd.lx" :y="nd.ly + 3" :fill="nd.color" font-size="8" font-weight="700" text-anchor="middle">{{ nd.name }}</text>
              </g>
            </svg>
            <div style="flex: 1">
              <div v-for="ln in castView.lanes" :key="ln" style="margin-bottom: 6px">
                <div style="font-size: 0.71rem" :style="{ color: castView.laneColors[ln] }"><strong>{{ ln }}</strong></div>
                <div style="display: flex; height: 10px; border-radius: 3px; background: rgba(30,41,59,0.75); overflow: hidden">
                  <div
                    v-for="t in visibleTokens"
                    :key="ln + t.idx"
                    style="flex: 1; cursor: pointer"
                    :style="{
                      background: t.idx === cursorIdx ? '#fbbf24' : castView.spkByTok[t.idx] === ln ? castView.laneColors[ln] : 'transparent',
                    }"
                    @click=";(stopPlay(), (cursorIdx = t.idx))"
                  />
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Syntax-Scrubbed Emergent / Unidentified Structure Discovery Summary -->
      <div v-if="discoveredSummary" class="panel-card" style="margin-top: 10px; padding: 10px 12px">
        <h4 class="panel-title" style="font-size: 0.88rem">
          Syntax-Scrubbed Structure Discovery (`{{ discoveredSummary.n_tokens_analyzed }}` content tok ·
          {{ (100 * discoveredSummary.local_fiber_energy_fraction_outside_blind64).toFixed(1) }}% fiber energy in Native-H⊥)
        </h4>
        <div v-if="discoveredSummary.active_known_spaces?.length" style="font-size: 0.72rem; color: #94a3b8; margin: 4px 0 8px">
          <strong style="color: #34d399">Top Active Mapped Spaces on Input:</strong>
          <span v-for="(ak, aki) in discoveredSummary.active_known_spaces.slice(0, 4)" :key="ak.space_id">
            {{ aki > 0 ? ' · ' : ' ' }}`{{ ak.space_id }}` (L{{ ak.layer }}, act={{ ak.activity_score }})
          </span>
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 8px; margin-top: 6px">
          <div
            v-for="d in discoveredSummary.discovered_spaces"
            :key="d.card.id"
            style="padding: 8px 10px; border-radius: 6px; border: 1px solid rgba(192,132,252,0.28); background: rgba(15,23,42,0.45); font-size: 0.73rem"
          >
            <div style="font-weight: 600; color: #e2e8f0">
              {{ SHAPE_BADGES[d.card.topology]?.icon || '◈' }} {{ d.card.title }}
            </div>
            <div style="color: #c084fc; font-size: 0.69rem; margin: 2px 0">
              {{ statusMeta(d.grounding_status).label }} · nearest `{{ d.nearest_atlas_space }}` (cos={{ d.nearest_overlap_cos }})
            </div>
            <div v-if="d.low_pole_contexts?.length" style="color: #94a3b8; font-size: 0.69rem; margin-top: 3px">
              <strong style="color: #fb7185">−Context:</strong> {{ d.low_pole_contexts[0] }}
            </div>
            <div v-if="d.high_pole_contexts?.length" style="color: #94a3b8; font-size: 0.69rem; margin-top: 2px">
              <strong style="color: #34d399">+Context:</strong> {{ d.high_pole_contexts[0] }}
            </div>
          </div>
        </div>
      </div>

      <!-- 3-Family Multi-Observer Consensus Epistemic Gate Card -->
      <div v-if="gateResult" class="panel-card" style="margin-top: 10px; padding: 10px 12px">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px">
          <div>
            <h4 class="panel-title" style="font-size: 0.88rem; margin: 0">
              🛡️ Multi-Observer Epistemic Consensus Gate (`M_eff = {{ gateResult.m_eff }}` families · {{ gateResult.elapsed_ms }} ms)
            </h4>
            <div style="font-size: 0.72rem; color: #94a3b8; margin-top: 2px">{{ gateResult.explanation }}</div>
          </div>
          <div style="display: flex; align-items: center; gap: 8px">
            <span
              style="padding: 3px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 600"
              :style="{
                background: gateResult.regime === 'grounded_consensus' ? 'rgba(16,185,129,0.18)' : 'rgba(244,63,94,0.18)',
                color: gateResult.regime === 'grounded_consensus' ? '#34d399' : '#fb7185',
              }"
            >
              {{ gateResult.regime }} · Trust {{ Math.round(100 * gateResult.epistemic_trust_score) }}%
            </span>
            <button type="button" class="btn-ghost" style="font-size: 0.68rem; padding: 1px 6px" @click="gateResult = null">✕</button>
          </div>
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px; margin-top: 8px">
          <div
            v-for="w in gateResult.witnesses"
            :key="w.model"
            style="padding: 7px 9px; border-radius: 6px; border: 1px solid rgba(148,163,184,0.2); background: rgba(15,23,42,0.45); font-size: 0.72rem"
          >
            <div style="display: flex; justify-content: space-between; font-weight: 600; color: #e2e8f0">
              <span>{{ w.model }} (`{{ w.family }}`)</span>
              <span style="color: #38bdf8">margin {{ w.answer_logit_margin.toFixed(2) }}</span>
            </div>
            <div style="color: #fbbf24; margin: 3px 0; font-family: monospace">{{ w.answer || '(empty)' }}</div>
            <div style="color: #94a3b8; font-size: 0.68rem">
              Pre-Fam z={{ w.pre_grounded_composite_z.toFixed(2) }} · Post-Verif z={{ w.post_verified_composite_z.toFixed(2) }}
            </div>
          </div>
        </div>
      </div>

      <!-- Cross-Architecture Causal Brain-to-Brain Subspace Transplant Result Card -->
      <div v-if="transplantResult" class="panel-card" style="margin-top: 10px; padding: 10px 12px">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px">
          <div>
            <h4 class="panel-title" style="font-size: 0.88rem; margin: 0">
              🧠⚡ Live Cross-Architecture Subspace Transplant (`{{ transplantResult.src_model }}` {{ transplantResult.src_dim }}d@L{{
                transplantResult.src_layer
              }}
              → `{{ transplantResult.dst_model }}` {{ transplantResult.dst_dim }}d@L{{ transplantResult.dst_layer }})
            </h4>
            <div style="font-size: 0.71rem; color: #94a3b8; margin-top: 2px">
              Space `{{ transplantResult.space_id }}` · 2-Float Stiefel Bridge Packet `[{{
                transplantResult.bridge_packet_2d.join(', ')
              }}]` · L2 Norm Drift `{{ transplantResult.max_rel_norm_drift.toExponential(2) }}` (`0.0%` geodesic)
            </div>
          </div>
          <div style="display: flex; align-items: center; gap: 8px">
            <span
              style="padding: 3px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 600; background: rgba(56,189,248,0.18); color: #38bdf8"
            >
              dst z: {{ transplantResult.baseline_dst_1d_z.toFixed(2) }} → {{ transplantResult.transplanted_dst_1d_z.toFixed(2) }} (Δ={{
                transplantResult.causal_dst_shift_1d_z >= 0 ? '+' : ''
              }}{{ transplantResult.causal_dst_shift_1d_z.toFixed(2) }})
            </span>
            <button type="button" class="btn-ghost" style="font-size: 0.68rem; padding: 1px 6px" @click="transplantResult = null">✕</button>
          </div>
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 8px; margin-top: 8px; font-size: 0.73rem">
          <div style="padding: 7px 9px; border-radius: 6px; background: rgba(15,23,42,0.5); border: 1px solid rgba(148,163,184,0.2)">
            <div style="font-weight: 600; color: #94a3b8; margin-bottom: 3px">Unpatched Baseline (`{{ transplantResult.dst_model }}`)</div>
            <div style="color: #e2e8f0; font-family: monospace">{{ transplantResult.baseline_continuation }}</div>
          </div>
          <div style="padding: 7px 9px; border-radius: 6px; background: rgba(16,185,129,0.08); border: 1px solid rgba(52,211,153,0.32)">
            <div style="font-weight: 600; color: #34d399; margin-bottom: 3px">
              With 2-Float `{{ transplantResult.src_model }}` Packet (`{{ transplantResult.gain }}×` SO(3) Geodesic)
            </div>
            <div style="color: #f8fafc; font-family: monospace">{{ transplantResult.transplanted_continuation }}</div>
          </div>
        </div>
      </div>

      <div v-if="!telemetry && !discoveredSummary && !gateResult && !transplantResult" class="panel-card" style="text-align: center; padding: 32px">
        <h3 class="panel-title">Ready to Map Live Token Generation</h3>
        <p class="panel-subtitle" style="max-width: 560px; margin: 8px auto">
          Click <strong>🎯 Auto-Pick Top</strong> to let the registry rank which grounded `.carto.npz` spaces light up on your prompt,
          or pick spaces across the 9 domains (including <strong>🔬 Unidentified Structures</strong>) and click
          <strong>🚀 Generate &amp; Track</strong>.
        </p>
      </div>
    </section>
  </div>
</template>
