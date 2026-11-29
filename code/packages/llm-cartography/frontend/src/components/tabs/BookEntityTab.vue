<script setup>
import { computed, nextTick, onActivated, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { PALETTE, apiPost, downloadJson, ensureLiveModel, store } from '../../composables/useCartographyStore'
import { useLayerScrubber } from '../../composables/useLayerScrubber'
import KpiStrip from '../KpiStrip.vue'
import ManifoldScatter from '../charts/ManifoldScatter.vue'
import MultiLineChart from '../charts/MultiLineChart.vue'

const selectedDemoIdx = ref(0)
const charsInput = ref('')
const passageInput = ref('')
const filterMode = ref('non_name') // 'non_name' or 'all'
const running = ref(false)
const errorMsg = ref('')
const result = ref(null)
const parsedPreview = ref({ clean_passage: '', character_names: [], mentions: [] })
const { curLayer, playing, togglePlay } = useLayerScrubber(() => (result.value?.n_layers || 1) - 1, {
  initialLayer: 14,
})

// Bi-directional hover & character-chain focus state
const hoveredFilteredIdx = ref(-1) // index inside `activeIndices` (from ManifoldScatter)
const hoveredGlobalMentionIdx = ref(-1) // index inside `passageView.mentions` (from text chips)
const pinnedCharId = ref(null) // click a character legend badge to isolate their links
const showLinks = ref(true)

const passageStageRef = ref(null)
const stageSize = ref({ w: 800, h: 200 })
const arcLinks = ref([])
let resizeObs = null
let parseDebounceTimer = null
let suppressNextParseWatch = false

function parseCharacterSpecsList(raw) {
  return String(raw || '')
    .split(/\n|;/)
    .flatMap((line) => (line.includes('|') ? [line.trim()] : line.split(',').map((s) => s.trim())))
    .filter(Boolean)
}

async function refreshServerMentionPreview() {
  const passage = passageInput.value || ''
  if (!passage.trim()) {
    parsedPreview.value = { clean_passage: '', character_names: [], mentions: [] }
    return
  }
  try {
    const res = await apiPost('/api/parse_mentions', {
      passage,
      characters: parseCharacterSpecsList(charsInput.value),
    })
    parsedPreview.value = res.result
  } catch {
    // Keep prior preview if transient edit fails
  }
}

function applyDemo(idx) {
  const demo = store.bookDemos[idx]
  if (!demo) return
  suppressNextParseWatch = true
  charsInput.value = demo.characters.join('\n')
  passageInput.value = demo.passage
  result.value = null
  pinnedCharId.value = null
  hoveredGlobalMentionIdx.value = -1
  hoveredFilteredIdx.value = -1
  if (demo.parsed_preview) {
    parsedPreview.value = demo.parsed_preview
  } else {
    refreshServerMentionPreview()
  }
}

watch([passageInput, charsInput], () => {
  if (suppressNextParseWatch) {
    suppressNextParseWatch = false
    return
  }
  if (parseDebounceTimer) clearTimeout(parseDebounceTimer)
  parseDebounceTimer = setTimeout(() => {
    refreshServerMentionPreview()
  }, 160)
})

watch(
  () => store.bookDemos,
  (demos) => {
    if (demos.length && !passageInput.value) {
      applyDemo(0)
    }
  },
  { immediate: true },
)

async function runBookTrace() {
  errorMsg.value = ''
  const characters = parseCharacterSpecsList(charsInput.value)

  running.value = true
  try {
    await ensureLiveModel()
    const res = await apiPost('/api/trace_book', {
      passage: passageInput.value,
      characters,
      compensate_length_drift: true,
    })
    result.value = res.result
    curLayer.value = res.result.peak_layer
    filterMode.value = res.result.n_non_name_mentions >= 4 ? 'non_name' : 'all'
    hoveredFilteredIdx.value = -1
    hoveredGlobalMentionIdx.value = -1
  } catch (err) {
    errorMsg.value = err.message
  } finally {
    running.value = false
  }
}

// Live preview from Python `/api/parse_mentions` (`parsed_preview` on presets), switching to tokenized `result` once traced
const passageView = computed(() => {
  if (result.value && result.value.clean_passage) {
    return {
      cleanPassage: result.value.clean_passage,
      characterNames: result.value.character_names || [],
      mentions: result.value.mentions || [],
    }
  }
  return {
    cleanPassage: parsedPreview.value.clean_passage || '',
    characterNames: parsedPreview.value.character_names || [],
    mentions: parsedPreview.value.mentions || [],
  }
})

const characterSummaries = computed(() => {
  const { characterNames, mentions } = passageView.value
  return characterNames.map((name, cid) => {
    const hits = mentions.filter((m) => m.char_id === cid)
    const nonNames = hits.filter((m) => !m.is_name).length
    return {
      cid,
      name,
      color: PALETTE[cid % PALETTE.length],
      total: hits.length,
      nonNames,
    }
  })
})

const highlightedSegments = computed(() => {
  const { cleanPassage: text, mentions } = passageView.value
  if (!text) return []
  const indexed = mentions.map((m, mIdx) => ({ m, mIdx })).sort((a, b) => a.m.char_pos - b.m.char_pos)
  const parts = []
  let cursor = 0
  indexed.forEach(({ m, mIdx }) => {
    if (m.char_pos < cursor) return
    if (m.char_pos > cursor) {
      parts.push({ text: text.slice(cursor, m.char_pos), mention: null, mIdx: -1 })
    }
    parts.push({ text: text.slice(m.char_pos, m.char_end), mention: m, mIdx })
    cursor = m.char_end
  })
  if (cursor < text.length) {
    parts.push({ text: text.slice(cursor), mention: null, mIdx: -1 })
  }
  return parts
})

// Compute smooth SVG Bezier links between consecutive mentions of the same character!
function recomputeCharacterArcs() {
  const el = passageStageRef.value
  if (!el) {
    arcLinks.value = []
    return
  }
  const wrapRect = el.getBoundingClientRect()
  if (wrapRect.width <= 10) return
  const scrollTop = el.scrollTop || 0
  const scrollLeft = el.scrollLeft || 0
  stageSize.value = {
    w: Math.max(el.clientWidth, Math.round(wrapRect.width)),
    h: Math.max(el.scrollHeight, Math.round(wrapRect.height)),
  }

  const nodesByIdx = new Map()
  const chipEls = el.querySelectorAll('[data-mention-idx]')
  chipEls.forEach((chip) => {
    const idx = Number(chip.getAttribute('data-mention-idx'))
    const rects = chip.getClientRects()
    if (!rects.length) return
    const r0 = rects[0]
    nodesByIdx.set(idx, {
      x: r0.left - wrapRect.left + scrollLeft + Math.min(r0.width * 0.5, 26),
      yTop: r0.top - wrapRect.top + scrollTop + 1,
      yMid: r0.top - wrapRect.top + scrollTop + r0.height * 0.5,
    })
  })

  const { mentions } = passageView.value
  const byChar = new Map()
  mentions.forEach((m, idx) => {
    const pos = nodesByIdx.get(idx)
    if (!pos) return
    if (!byChar.has(m.char_id)) byChar.set(m.char_id, [])
    byChar.get(m.char_id).push({ m, idx, ...pos })
  })

  const links = []
  byChar.forEach((arr, cid) => {
    arr.sort((a, b) => a.m.char_pos - b.m.char_pos)
    const color = PALETTE[cid % PALETTE.length]
    for (let i = 0; i < arr.length - 1; i++) {
      const a = arr[i]
      const b = arr[i + 1]
      const dx = b.x - a.x
      const dy = b.yTop - a.yTop
      let dPath = ''
      if (Math.abs(dy) < 9) {
        // Same text line: graceful overhead quadratic/cubic arch in the inter-line channel
        const span = Math.abs(dx)
        const lift = Math.min(23, Math.max(10, span * 0.11 + (cid % 3) * 2.2))
        const midY = Math.min(a.yTop, b.yTop) - lift
        dPath = `M ${a.x.toFixed(1)},${a.yTop.toFixed(1)} C ${(a.x + dx * 0.25).toFixed(1)},${midY.toFixed(1)} ${(b.x - dx * 0.25).toFixed(1)},${midY.toFixed(1)} ${b.x.toFixed(1)},${b.yTop.toFixed(1)}`
      } else {
        // Cross-line jump: smooth curved S-arch lifting from top of A and landing cleanly into top of B
        const liftA = 13 + (cid % 3) * 2.5
        const liftB = 15 + (cid % 3) * 2.5
        dPath = `M ${a.x.toFixed(1)},${a.yTop.toFixed(1)} C ${a.x.toFixed(1)},${(a.yTop - liftA).toFixed(1)} ${b.x.toFixed(1)},${(b.yTop - liftB).toFixed(1)} ${b.x.toFixed(1)},${b.yTop.toFixed(1)}`
      }
      links.push({
        key: `arc-${cid}-${a.idx}-${b.idx}`,
        cid,
        fromIdx: a.idx,
        toIdx: b.idx,
        ax: a.x,
        ay: a.yTop,
        bx: b.x,
        by: b.yTop,
        color,
        d: dPath,
      })
    }
  })
  arcLinks.value = links
}

watch(
  () => [passageView.value.cleanPassage, passageView.value.mentions.length],
  async () => {
    await nextTick()
    recomputeCharacterArcs()
  },
  { immediate: true },
)

onMounted(() => {
  nextTick(recomputeCharacterArcs)
  if (typeof ResizeObserver !== 'undefined') {
    resizeObs = new ResizeObserver(() => recomputeCharacterArcs())
    if (passageStageRef.value) resizeObs.observe(passageStageRef.value)
  }
})

onActivated(() => {
  nextTick(recomputeCharacterArcs)
})

onBeforeUnmount(() => {
  if (resizeObs) resizeObs.disconnect()
  if (parseDebounceTimer) clearTimeout(parseDebounceTimer)
})

const activeIndices = computed(() => {
  const r = result.value
  if (!r) return []
  return r.mentions
    .map((m, idx) => ({ m, idx }))
    .filter(({ m }) => (filterMode.value === 'non_name' && r.n_non_name_mentions >= 2 ? !m.is_name : true))
    .map(({ idx }) => idx)
})

// Resolved active mention index in `passageView.mentions` from either text hover or scatter hover
const activeGlobalMentionIdx = computed(() => {
  if (hoveredGlobalMentionIdx.value >= 0) return hoveredGlobalMentionIdx.value
  if (hoveredFilteredIdx.value >= 0 && hoveredFilteredIdx.value < activeIndices.value.length) {
    return activeIndices.value[hoveredFilteredIdx.value]
  }
  return -1
})

const activeFocusCharId = computed(() => {
  if (activeGlobalMentionIdx.value >= 0) {
    return passageView.value.mentions[activeGlobalMentionIdx.value]?.char_id ?? null
  }
  return pinnedCharId.value
})

const scatterHighlightIdx = computed(() => {
  if (hoveredGlobalMentionIdx.value < 0) return -1
  return activeIndices.value.indexOf(hoveredGlobalMentionIdx.value)
})

function arcOpacity(arc) {
  const focus = activeFocusCharId.value
  if (focus === null) return 0.34
  if (arc.cid !== focus) return 0.06
  if (activeGlobalMentionIdx.value >= 0 && (arc.fromIdx === activeGlobalMentionIdx.value || arc.toIdx === activeGlobalMentionIdx.value)) {
    return 0.92
  }
  return 0.72
}

function arcWidth(arc) {
  const focus = activeFocusCharId.value
  if (focus !== null && arc.cid === focus) {
    if (activeGlobalMentionIdx.value >= 0 && (arc.fromIdx === activeGlobalMentionIdx.value || arc.toIdx === activeGlobalMentionIdx.value)) {
      return 2.6
    }
    return 2.0
  }
  return 1.65
}

const filteredScatter = computed(() => {
  const r = result.value
  if (!r) return { xs: [], ys: [], cls: [], kinds: [] }
  const [allX, allY] = r.xy_by_layer[curLayer.value] || [[], []]
  const idxs = activeIndices.value
  return {
    xs: idxs.map((i) => allX[i]),
    ys: idxs.map((i) => allY[i]),
    cls: idxs.map((i) => r.mentions[i].char_id),
    kinds: idxs.map((i) => (r.mentions[i].is_name ? 'circle' : 'triangle')),
  }
})

const kpiItems = computed(() => {
  const r = result.value
  if (!r) {
    const tot = passageView.value.mentions.length
    const nn = passageView.value.mentions.filter((m) => !m.is_name).length
    return [
      { value: `${nn} non-name / ${tot} tot`, label: 'Detected Mentions in Story', accent: 'var(--accent-sky)' },
      { value: 'Click Trace →', label: 'L0 Embed AUROC (Chance=0.50)' },
      { value: '—', label: 'Peak Coreference Layer' },
      { value: '—', label: 'Name ↔ Pronoun Binding' },
      { value: '—', label: 'Single-Pass Latency' },
    ]
  }
  const hasNN = r.non_name_separation_auroc_by_layer?.length > 0
  const cb = r.name_to_non_name_auroc_by_layer || []
  const cbPeak = cb.length ? Math.max(...cb).toFixed(3) : '—'
  return [
    {
      value: `${r.n_non_name_mentions} non-name / ${r.mentions.length} tot`,
      label: `${r.seq_tokens} Tokens (Clean Prose)`,
      accent: 'var(--accent-sky)',
    },
    {
      value: hasNN ? r.L0_non_name_auroc.toFixed(3) : r.entity_separation_auroc_by_layer[0].toFixed(3),
      label: hasNN ? 'L0 Name-Free AUROC (~0.50)' : 'L0 Token Embed AUROC',
      accent: 'var(--accent-amber)',
    },
    {
      value: `L${r.peak_layer} (${r.peak_auroc.toFixed(3)})`,
      label: hasNN ? 'Peak Name-Free AUROC' : 'Peak Slot AUROC',
      accent: 'var(--accent-emerald)',
    },
    {
      value: cbPeak,
      label: 'Peak Name ↔ Pronoun/Quote Slot',
      accent: 'var(--accent-violet)',
    },
    {
      value: `${r.elapsed_ms} ms`,
      label: `${r.model_name} Latency`,
      accent: 'var(--accent-sky)',
    },
  ]
})

const curveSeries = computed(() => {
  const r = result.value
  if (!r) return []
  const out = []
  if (r.non_name_separation_auroc_by_layer?.length) {
    out.push({
      label: 'Name-Free Only (Pronouns / Roles / Untagged Quotes)',
      color: '#34d399',
      values: r.non_name_separation_auroc_by_layer,
      width: 2.6,
    })
  }
  out.push({
    label: 'All Mentions',
    color: '#38bdf8',
    values: r.entity_separation_auroc_by_layer,
    width: 1.9,
  })
  if (r.name_to_non_name_auroc_by_layer?.length) {
    out.push({
      label: 'Name ↔ Pronoun/Quote Slot Transfer',
      color: '#a78bfa',
      values: r.name_to_non_name_auroc_by_layer,
      width: 1.8,
      dashed: true,
    })
  }
  return out
})

const hoveredMention = computed(() => {
  const gIdx = activeGlobalMentionIdx.value
  if (gIdx < 0 || gIdx >= passageView.value.mentions.length) return null
  return passageView.value.mentions[gIdx]
})
</script>

<template>
  <div class="workspace-split">
    <aside class="sidebar-pane">
      <div class="panel-header">
        <h3 class="panel-title">Narrative Coreference &amp; Dialogue</h3>
      </div>

      <label class="field-label">Preset Story Passage</label>
      <select v-model.number="selectedDemoIdx" style="width: 100%" @change="applyDemo(selectedDemoIdx)">
        <option v-for="(b, idx) in store.bookDemos" :key="idx" :value="idx">
          {{ b.title }}
        </option>
      </select>

      <div>
        <label class="field-label">Characters &amp; Optional Aliases (`Name | alias 1, alias 2`)</label>
        <textarea
          v-model="charsInput"
          rows="3"
          style="width: 100%; resize: vertical; font-size: 12px"
          placeholder="Clara | the archivist, the cryptographer&#10;Elena | the surgeon, the physician"
        />
      </div>

      <div>
        <label class="field-label">
          Editable Source Text
          <span class="panel-subtitle">(optional `she&#123;&#123;Clara&#125;&#125;` or `"quote"&#123;&#123;Vera&#125;&#125;` tags stripped before LLM!)</span>
        </label>
        <textarea v-model="passageInput" rows="11" style="width: 100%; resize: vertical; font-size: 11.8px" />
      </div>

      <button type="button" :disabled="running" @click="runBookTrace">
        {{ running ? '⏳ Tracing Pronouns, Roles & Quotes...' : '🔍 Trace Coreference & Speaker Slots' }}
      </button>

      <div v-if="errorMsg" class="error-alert">{{ errorMsg }}</div>

      <div class="panel-card" style="font-size: 11.5px; line-height: 1.5; color: var(--text-secondary)">
        <strong style="color: var(--text-primary)">How Non-Lexical Probing Works:</strong>
        All silent <code>&#123;&#123;Character&#125;&#125;</code> ground-truth tags are stripped <em>before</em>
        tokenization so the LLM reads 100% clean unannotated prose (shown first on the right with co-referring thread
        links).
      </div>
    </aside>

    <section class="content-pane">
      <!-- 1. SHOWN FIRST: Clean Unannotated Text Seen by LLM + Semi-Transparent Character Coreference Links -->
      <div class="panel-card passage-hero-card">
        <div class="passage-header">
          <div>
            <h3 class="panel-title">
              Clean Unannotated Text Seen by LLM
              <span class="panel-subtitle" style="margin-left: 6px">
                (▲ = pronoun / epithet / untagged quote · ● = proper name · curved links connect each character's thread)
              </span>
            </h3>
          </div>

          <div class="char-filter-bar">
            <button
              type="button"
              class="char-pill-btn"
              :class="{ active: pinnedCharId === null }"
              @click="pinnedCharId = null"
            >
              All Threads
            </button>
            <button
              v-for="cs in characterSummaries"
              :key="cs.cid"
              type="button"
              class="char-pill-btn"
              :class="{ active: pinnedCharId === cs.cid }"
              :style="{
                borderColor: pinnedCharId === cs.cid ? cs.color : 'var(--border-subtle)',
                color: cs.color,
              }"
              @click="pinnedCharId = pinnedCharId === cs.cid ? null : cs.cid"
            >
              <span class="dot" :style="{ background: cs.color }" />
              {{ cs.name }} ({{ cs.nonNames }}▲ / {{ cs.total }})
            </button>
            <label class="links-toggle">
              <input v-model="showLinks" type="checkbox" />
              Links
            </label>
          </div>
        </div>

        <div ref="passageStageRef" class="clean-passage-stage">
          <!-- Semi-Transparent Curved SVG Coreference Links Between Same-Character Mentions -->
          <svg
            v-if="showLinks && arcLinks.length"
            class="coref-svg-overlay"
            :width="stageSize.w"
            :height="stageSize.h"
            :viewBox="`0 0 ${stageSize.w} ${stageSize.h}`"
          >
            <g v-for="arc in arcLinks" :key="arc.key">
              <path
                :d="arc.d"
                fill="none"
                :stroke="arc.color"
                :stroke-width="arcWidth(arc)"
                :stroke-opacity="arcOpacity(arc)"
                stroke-linecap="round"
              />
              <circle
                :cx="arc.ax"
                :cy="arc.ay"
                r="2.2"
                :fill="arc.color"
                :fill-opacity="Math.min(1, arcOpacity(arc) + 0.15)"
              />
              <circle
                :cx="arc.bx"
                :cy="arc.by"
                r="2.2"
                :fill="arc.color"
                :fill-opacity="Math.min(1, arcOpacity(arc) + 0.15)"
              />
            </g>
          </svg>

          <!-- Clean Prose Text + Interactive Mention Chips -->
          <div class="clean-prose-body">
            <template v-for="(seg, idx) in highlightedSegments" :key="idx">
              <span
                v-if="seg.mention"
                :data-mention-idx="seg.mIdx"
                class="char-chip"
                :class="{
                  dimmed: activeFocusCharId !== null && seg.mention.char_id !== activeFocusCharId,
                  focused: activeGlobalMentionIdx === seg.mIdx,
                }"
                :style="{
                  color: PALETTE[seg.mention.char_id % PALETTE.length],
                  borderColor: PALETTE[seg.mention.char_id % PALETTE.length],
                  background:
                    activeGlobalMentionIdx === seg.mIdx
                      ? `${PALETTE[seg.mention.char_id % PALETTE.length]}38`
                      : `${PALETTE[seg.mention.char_id % PALETTE.length]}18`,
                }"
                :title="`${seg.mention.mention_kind} → ${seg.mention.name}${seg.mention.token_idx !== undefined ? ` (token #${seg.mention.token_idx})` : ''}`"
                @mouseenter="hoveredGlobalMentionIdx = seg.mIdx"
                @mouseleave="hoveredGlobalMentionIdx = -1"
              >
                <span class="kind-glyph">{{ seg.mention.is_name ? '●' : '▲' }}</span>{{ seg.text
                }}<sup v-if="!seg.mention.is_name" class="ref-tag">→{{ seg.mention.name }}</sup>
              </span>
              <template v-else>{{ seg.text }}</template>
            </template>
          </div>
        </div>
      </div>

      <!-- 2. KPI Strip & Layer Scrubber -->
      <KpiStrip :items="kpiItems" />

      <div v-if="result" class="control-strip">
        <span class="badge sky" style="min-width: 245px">
          Layer L{{ curLayer }} / L{{ result.n_layers - 1 }} ·
          <template v-if="result.non_name_separation_auroc_by_layer?.length">
            Name-Free AUROC = {{ result.non_name_separation_auroc_by_layer[curLayer].toFixed(3) }}
          </template>
          <template v-else>
            Slot AUROC = {{ result.entity_separation_auroc_by_layer[curLayer].toFixed(3) }}
          </template>
        </span>

        <input v-model.number="curLayer" type="range" min="0" :max="result.n_layers - 1" style="flex: 1" />

        <button type="button" class="btn-secondary" @click="togglePlay">
          {{ playing ? '⏸ Pause' : `▶ L0 → L${result.n_layers - 1}` }}
        </button>

        <select v-if="result.n_non_name_mentions >= 2" v-model="filterMode" style="font-size: 12px">
          <option value="non_name">▲ Name-Free Only ({{ result.n_non_name_mentions }})</option>
          <option value="all">▲ + ● All Mentions ({{ result.mentions.length }})</option>
        </select>

        <button type="button" class="btn-ghost" @click="downloadJson(result, 'book_coreference_trace.json')">
          ⬇ Export JSON
        </button>
      </div>

      <!-- 3. Geometric Simplex & All-Layer Emergence Charts -->
      <div v-if="result" class="two-col-grid">
        <div class="panel-card">
          <div class="panel-header">
            <h3 class="panel-title">Entity &amp; Speaker Slot Simplex @ L{{ curLayer }}</h3>
            <span class="panel-subtitle">▲ pronoun/role/quote · ● name</span>
          </div>
          <ManifoldScatter
            :xs="filteredScatter.xs"
            :ys="filteredScatter.ys"
            :cls="filteredScatter.cls"
            :point-kinds="filteredScatter.kinds"
            :class-labels="result.character_names"
            :highlight-idx="scatterHighlightIdx"
            @hover="(idx) => (hoveredFilteredIdx = idx)"
          />
          <div class="hint-box">
            <template v-if="hoveredMention">
              <strong style="color: var(--accent-sky)">
                [{{ hoveredMention.mention_kind }}: "{{ hoveredMention.surface }}" → {{ hoveredMention.name }}
                <template v-if="hoveredMention.token_idx !== undefined">@ tok #{{ hoveredMention.token_idx }}</template>]
              </strong>
              <template v-if="hoveredMention.snippet">"…{{ hoveredMention.snippet }}…"</template>
            </template>
            <template v-else>
              Hover any chip in the story above or any ▲ point here to trace how identical pronouns (<code>she</code>),
              roles (<code>the surgeon</code>), or untagged quotes bind to their character slot!
            </template>
          </div>
        </div>

        <div class="panel-card">
          <h3 class="panel-title">Non-Lexical Coreference &amp; Speaker Emergence (L0 → L_max)</h3>
          <MultiLineChart
            :series="curveSeries"
            :x-labels="Array.from({ length: result.n_layers }, (_, i) => `L${i}`)"
            :y-min="0.38"
            :y-max="1.03"
            :ref-y="0.5"
            ref-label="Chance (0.50)"
            :cursor-frac="curLayer / Math.max(1, result.n_layers - 1)"
            x-axis-label="Layer Index (L0 Token Embed → L_max)"
            y-axis-label="Pairwise Entity-Slot AUROC"
            :height="300"
          />
        </div>
      </div>

      <div v-else class="trace-cta-bar">
        <span>
          👆 Hover any character pill or highlighted mention above to inspect its co-reference chain, then click
          <strong>🔍 Trace Coreference &amp; Speaker Slots</strong> to run a live all-layer forward pass!
        </span>
        <button type="button" class="btn-emerald" :disabled="running" @click="runBookTrace">
          {{ running ? '⏳ Tracing…' : '🔍 Run All-Layer Trace Now' }}
        </button>
      </div>
    </section>
  </div>
</template>

<style scoped>
.passage-hero-card {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.passage-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.char-filter-bar {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.char-pill-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: 999px;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  color: var(--text-secondary);
  font-size: 11.5px;
  font-weight: 600;
}

.char-pill-btn.active {
  background: rgba(56, 189, 248, 0.14);
}

.dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
}

.links-toggle {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11.5px;
  color: var(--text-muted);
  margin-left: 4px;
  cursor: pointer;
}

.clean-passage-stage {
  position: relative;
  background: #080d18;
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  padding: 28px 16px 14px;
  max-height: 270px;
  overflow-y: auto;
}

.coref-svg-overlay {
  position: absolute;
  top: 0;
  left: 0;
  pointer-events: none;
  z-index: 2;
}

.clean-prose-body {
  position: relative;
  z-index: 1;
  white-space: pre-wrap;
  font-size: 13px;
  line-height: 2.38;
  color: #cbd5e1;
}

.char-chip {
  display: inline-block;
  line-height: 1.35;
  padding: 1px 6px;
  border-radius: 5px;
  border: 1px solid;
  font-weight: 650;
  margin: 0 2px;
  cursor: pointer;
  transition: opacity 0.15s ease, transform 0.12s ease, background 0.15s ease;
}

.char-chip.dimmed {
  opacity: 0.28;
}

.char-chip.focused {
  transform: translateY(-1px);
  box-shadow: 0 0 0 2px rgba(248, 250, 252, 0.22);
}

.kind-glyph {
  font-size: 9px;
  margin-right: 3px;
  opacity: 0.85;
}

.ref-tag {
  font-size: 9.5px;
  font-weight: 700;
  opacity: 0.9;
  margin-left: 2px;
}

.trace-cta-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
  background: var(--bg-card);
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius-md);
  padding: 14px 18px;
  font-size: 12.8px;
  color: var(--text-secondary);
}
</style>
