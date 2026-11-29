<script setup>
import { computed, ref } from 'vue'

const props = defineProps({
  spaces: { type: Array, required: true },
  modelKey: { type: String, default: 'qwen' },
  selectedSpace: { type: Number, default: 0 },
  selectedLayer: { type: Number, default: 14 },
})

const emit = defineEmits(['select'])

const hoverInfo = ref(null)

const STOPS = [
  [255, 255, 217],
  [199, 233, 180],
  [65, 182, 196],
  [34, 94, 168],
  [8, 29, 88],
]

function colorScale(v) {
  const t = Math.max(0, Math.min(1, (v - 0.48) / 0.52))
  const f = t * (STOPS.length - 1)
  const i = Math.min(Math.floor(f), STOPS.length - 2)
  const a = f - i
  const r = Math.round(STOPS[i][0] * (1 - a) + STOPS[i + 1][0] * a)
  const g = Math.round(STOPS[i][1] * (1 - a) + STOPS[i + 1][1] * a)
  const b = Math.round(STOPS[i][2] * (1 - a) + STOPS[i + 1][2] * a)
  return `rgb(${r},${g},${b})`
}

function curveFor(sp) {
  if (props.modelKey === 'q9b' && sp.q9b_b64) return sp.q9b_b64
  if (props.modelKey === 'lfm' && sp.lfm_b64) return sp.lfm_b64
  if (props.modelKey === 'smol' && sp.smol_b64) return sp.smol_b64
  return sp.qwen_b64 || []
}

const nLayers = computed(() => {
  if (!props.spaces.length) return 25
  return curveFor(props.spaces[0]).length || 25
})

const rows = computed(() =>
  props.spaces.map((sp, rIdx) => {
    const arr = curveFor(sp)
    let pk = 0
    for (let c = 1; c < arr.length; c++) {
      if (arr[c] > arr[pk]) pk = c
    }
    const shortTitle = sp.title.length > 22 ? `${sp.title.slice(0, 21)}…` : sp.title
    return {
      rIdx,
      title: sp.title,
      shortTitle,
      arr,
      pk,
    }
  }),
)

const padL = 158
const padR = 8
const padT = 8
const padB = 22
const svgW = 400
const rowH = 19.5
const svgH = computed(() => padT + padB + Math.max(1, props.spaces.length) * rowH)
const plotW = svgW - padL - padR
const cellW = computed(() => plotW / Math.max(1, nLayers.value))

const xTicks = computed(() => {
  const n = nLayers.value
  const step = Math.max(1, Math.round((n - 1) / 6))
  const out = []
  for (let l = 0; l < n; l += step) out.push(l)
  if (out[out.length - 1] !== n - 1 && n - 1 - out[out.length - 1] > 1) {
    out.push(n - 1)
  }
  return out
})
</script>

<template>
  <div class="tomo-wrap">
    <svg
      :viewBox="`0 0 ${svgW} ${svgH}`"
      class="tomo-svg"
      @mouseleave="hoverInfo = null"
    >
      <g v-for="row in rows" :key="row.rIdx">
        <text
          :x="4"
          :y="padT + (row.rIdx + 0.72) * rowH"
          class="row-lbl"
          :class="{ active: row.rIdx === selectedSpace }"
          @click="emit('select', { space: row.rIdx, layer: selectedLayer })"
        >
          {{ row.shortTitle }}
        </text>

        <rect
          v-for="(val, cIdx) in row.arr"
          :key="cIdx"
          :x="padL + cIdx * cellW"
          :y="padT + row.rIdx * rowH"
          :width="cellW + 0.35"
          :height="rowH - 0.8"
          :fill="colorScale(val)"
          class="cell-rect"
          @click="emit('select', { space: row.rIdx, layer: cIdx })"
          @mouseenter="hoverInfo = { title: row.title, layer: cIdx, val }"
        />

        <circle
          :cx="padL + (row.pk + 0.5) * cellW"
          :cy="padT + (row.rIdx + 0.48) * rowH"
          r="2.6"
          fill="#ef4444"
          stroke="#ffffff"
          stroke-width="0.6"
          pointer-events="none"
        />
      </g>

      <!-- Selected Space Row Highlight -->
      <rect
        v-if="rows.length"
        :x="padL"
        :y="padT + selectedSpace * rowH"
        :width="plotW"
        :height="rowH - 0.8"
        fill="none"
        stroke="#38bdf8"
        stroke-width="1.6"
        pointer-events="none"
      />

      <!-- Selected Layer Column Highlight -->
      <rect
        v-if="rows.length"
        :x="padL + selectedLayer * cellW"
        :y="padT"
        :width="cellW"
        :height="rows.length * rowH"
        fill="none"
        stroke="#fbbf24"
        stroke-width="1.4"
        pointer-events="none"
      />

      <!-- X-Axis Layer Ticks -->
      <text
        v-for="l in xTicks"
        :key="l"
        :x="padL + (l + 0.5) * cellW"
        :y="svgH - 6"
        text-anchor="middle"
        class="axis-tick"
      >
        L{{ l }}
      </text>
    </svg>

    <div class="colorbar-row">
      <span>0.50 (Chance)</span>
      <div class="colorbar-grad" />
      <span>1.00 (Exact)</span>
    </div>

    <div class="tomo-tip">
      <template v-if="hoverInfo">
        <strong>{{ hoverInfo.title }}</strong> · Layer <code>L{{ hoverInfo.layer }}</code> · AUROC =
        <code>{{ hoverInfo.val.toFixed(3) }}</code>
      </template>
      <template v-else>
        Click any row to select concept space or any column to scrub layer (red dot = peak layer).
      </template>
    </div>
  </div>
</template>

<style scoped>
.tomo-wrap {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.tomo-svg {
  width: 100%;
  height: auto;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  user-select: none;
}

.row-lbl {
  font-size: 9.6px;
  fill: var(--text-secondary);
  cursor: pointer;
}
.row-lbl.active {
  fill: var(--accent-sky);
  font-weight: 700;
}

.cell-rect {
  cursor: pointer;
}
.cell-rect:hover {
  opacity: 0.88;
}

.axis-tick {
  font-family: var(--font-mono);
  font-size: 9.5px;
  fill: var(--text-muted);
}

.colorbar-row {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 11px;
  color: var(--text-muted);
}

.colorbar-grad {
  flex: 1;
  height: 7px;
  border-radius: 999px;
  background: linear-gradient(90deg, #ffffd9, #c7e9b4, #41b6c4, #225ea8, #081d58);
}

.tomo-tip {
  font-size: 11.5px;
  color: var(--text-muted);
  min-height: 20px;
}
.tomo-tip code {
  font-family: var(--font-mono);
  color: var(--accent-sky);
}
</style>
