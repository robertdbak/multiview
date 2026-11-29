<script setup>
import { computed, reactive, ref } from 'vue'

const props = defineProps({
  series: { type: Array, required: true },
  xLabels: { type: Array, default: () => [] },
  yMin: { type: Number, default: 0.4 },
  yMax: { type: Number, default: 1.03 },
  refY: { type: Number, default: null },
  refLabel: { type: String, default: '' },
  cursorFrac: { type: Number, default: null },
  verticalMarkers: { type: Array, default: () => [] },
  shadedBands: { type: Array, default: () => [] },
  xAxisLabel: { type: String, default: '' },
  yAxisLabel: { type: String, default: '' },
  height: { type: Number, default: 280 },
})

const hidden = reactive({})
const hoverFrac = ref(null)

const W = 540
const H = computed(() => props.height)
const padL = 46
const padR = 16
const padT = 16
const padB = 34

const plotW = W - padL - padR
const plotH = computed(() => H.value - padT - padB)

function yMap(v) {
  const clamped = Math.max(props.yMin, Math.min(props.yMax, v))
  return padT + ((props.yMax - clamped) / Math.max(1e-6, props.yMax - props.yMin)) * plotH.value
}

function toggleSeries(label) {
  hidden[label] = !hidden[label]
}

const yTicks = computed(() => {
  const out = []
  for (let i = 0; i <= 4; i++) {
    const v = props.yMin + (i / 4) * (props.yMax - props.yMin)
    out.push(v)
  }
  return out
})

const xTickItems = computed(() => {
  const lbls = props.xLabels || []
  if (!lbls.length) return []
  if (lbls.length <= 8) {
    return lbls.map((text, idx) => ({
      text,
      x: padL + (idx / Math.max(1, lbls.length - 1)) * plotW,
    }))
  }
  const step = Math.max(1, Math.ceil((lbls.length - 1) / 6))
  const out = []
  for (let i = 0; i < lbls.length; i += step) {
    out.push({
      text: lbls[i],
      x: padL + (i / Math.max(1, lbls.length - 1)) * plotW,
    })
  }
  return out
})

const renderedSeries = computed(() =>
  props.series
    .filter((sr) => sr.values && sr.values.length && !hidden[sr.label])
    .map((sr) => {
      const n = sr.values.length
      const coords = sr.values.map((v, k) => {
        const fx = sr.xs ? sr.xs[k] : k / Math.max(1, n - 1)
        return `${(padL + fx * plotW).toFixed(1)},${yMap(v).toFixed(1)}`
      })
      return {
        ...sr,
        d: `M ${coords.join(' L ')}`,
      }
    }),
)

function onSvgMove(ev) {
  const rect = ev.currentTarget.getBoundingClientRect()
  const svgX = ((ev.clientX - rect.left) / rect.width) * W
  const f = (svgX - padL) / plotW
  hoverFrac.value = f >= 0 && f <= 1 ? f : null
}

const hoverSummary = computed(() => {
  if (hoverFrac.value === null) return null
  const f = hoverFrac.value
  const xLbl = props.xLabels.length
    ? props.xLabels[Math.round(f * (props.xLabels.length - 1))]
    : `${Math.round(f * 100)}%`
  const items = props.series
    .filter((sr) => sr.values && sr.values.length && !hidden[sr.label])
    .map((sr) => {
      const idx = Math.min(sr.values.length - 1, Math.max(0, Math.round(f * (sr.values.length - 1))))
      return {
        label: sr.label,
        color: sr.color,
        val: sr.values[idx],
      }
    })
  return { xLbl, items }
})
</script>

<template>
  <div class="line-chart-wrap">
    <!-- Toggleable HTML Legend Pills -->
    <div class="legend-bar">
      <button
        v-for="sr in series"
        :key="sr.label"
        type="button"
        class="legend-pill"
        :class="{ muted: hidden[sr.label] }"
        @click="toggleSeries(sr.label)"
      >
        <span class="swatch" :style="{ background: sr.color }" />
        <span>{{ sr.label }}</span>
      </button>
    </div>

    <svg
      :viewBox="`0 0 ${W} ${H}`"
      class="line-svg"
      @mousemove="onSvgMove"
      @mouseleave="hoverFrac = null"
    >
      <!-- Optional Shaded Operator Bands -->
      <rect
        v-for="(b, idx) in shadedBands"
        :key="`b-${idx}`"
        :x="padL + b.startFrac * plotW"
        :y="padT"
        :width="Math.max(2, b.widthFrac * plotW)"
        :height="plotH"
        :fill="b.color || 'rgba(251, 191, 36, 0.12)'"
      />

      <!-- Horizontal Gridlines -->
      <g v-for="(yv, idx) in yTicks" :key="`yg-${idx}`">
        <line
          :x1="padL"
          :y1="yMap(yv)"
          :x2="padL + plotW"
          :y2="yMap(yv)"
          stroke="#1c2840"
          stroke-width="1"
        />
        <text :x="padL - 6" :y="yMap(yv) + 3.5" text-anchor="end" class="tick-lbl">
          {{ Math.abs(yv) >= 100 ? Math.round(yv) : yv.toFixed(2) }}
        </text>
      </g>

      <!-- Reference Threshold Line -->
      <g v-if="refY !== null && refY >= yMin && refY <= yMax">
        <line
          :x1="padL"
          :y1="yMap(refY)"
          :x2="padL + plotW"
          :y2="yMap(refY)"
          stroke="#64748b"
          stroke-width="1.2"
          stroke-dasharray="4 4"
        />
        <text v-if="refLabel" :x="padL + plotW - 4" :y="yMap(refY) - 4" text-anchor="end" class="ref-lbl">
          {{ refLabel }}
        </text>
      </g>

      <!-- Vertical Cliff / Gate Markers -->
      <g v-for="(vm, idx) in verticalMarkers" :key="`vm-${idx}`">
        <line
          :x1="padL + vm.frac * plotW"
          :y1="padT"
          :x2="padL + vm.frac * plotW"
          :y2="padT + plotH"
          :stroke="vm.color || '#f59e0b'"
          stroke-width="1.3"
          stroke-dasharray="5 3"
        />
        <text
          v-if="vm.label"
          :x="padL + vm.frac * plotW + 4"
          :y="padT + 11"
          :fill="vm.color || '#f59e0b'"
          class="ref-lbl"
        >
          {{ vm.label }}
        </text>
      </g>

      <!-- Selected Layer Cursor -->
      <line
        v-if="cursorFrac !== null"
        :x1="padL + cursorFrac * plotW"
        :y1="padT"
        :x2="padL + cursorFrac * plotW"
        :y2="padT + plotH"
        stroke="#fbbf24"
        stroke-width="1.5"
        stroke-dasharray="4 3"
      />

      <!-- Data Series Paths -->
      <path
        v-for="sr in renderedSeries"
        :key="sr.label"
        :d="sr.d"
        fill="none"
        :stroke="sr.color"
        :stroke-width="sr.width || 2.2"
        :stroke-dasharray="sr.dashed ? '5 3' : undefined"
        stroke-linejoin="round"
        stroke-linecap="round"
      />

      <!-- Hover Crosshair -->
      <line
        v-if="hoverFrac !== null"
        :x1="padL + hoverFrac * plotW"
        :y1="padT"
        :x2="padL + hoverFrac * plotW"
        :y2="padT + plotH"
        stroke="#94a3b8"
        stroke-width="1"
        stroke-opacity="0.55"
      />

      <!-- X-Axis Ticks -->
      <text
        v-for="(xt, idx) in xTickItems"
        :key="`xt-${idx}`"
        :x="xt.x"
        :y="H - 14"
        text-anchor="middle"
        class="tick-lbl"
      >
        {{ xt.text }}
      </text>

      <text v-if="xAxisLabel" :x="padL + plotW / 2" :y="H - 2" text-anchor="middle" class="axis-title">
        {{ xAxisLabel }}
      </text>
      <text
        v-if="yAxisLabel"
        :x="11"
        :y="padT + plotH / 2"
        text-anchor="middle"
        :transform="`rotate(-90 11 ${padT + plotH / 2})`"
        class="axis-title"
      >
        {{ yAxisLabel }}
      </text>
    </svg>

    <div v-if="hoverSummary" class="hover-readout">
      <span class="readout-pos">{{ hoverSummary.xLbl }}:</span>
      <span v-for="it in hoverSummary.items" :key="it.label" class="readout-item">
        <span class="swatch" :style="{ background: it.color }" />
        {{ it.label }} = <code>{{ Number(it.val).toFixed(3) }}</code>
      </span>
    </div>
  </div>
</template>

<style scoped>
.line-chart-wrap {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.legend-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.legend-pill {
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: 999px;
  padding: 3px 9px;
  font-size: 11px;
  font-weight: 500;
  color: var(--text-secondary);
}

.legend-pill.muted {
  opacity: 0.4;
  text-decoration: line-through;
}

.swatch {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  display: inline-block;
}

.line-svg {
  width: 100%;
  height: auto;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
}

.tick-lbl {
  font-family: var(--font-mono);
  font-size: 9.5px;
  fill: var(--text-muted);
}

.ref-lbl {
  font-size: 9.5px;
  font-weight: 600;
  fill: var(--text-muted);
}

.axis-title {
  font-size: 10px;
  fill: var(--text-muted);
}

.hover-readout {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  font-size: 11.5px;
  color: var(--text-secondary);
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  padding: 5px 10px;
}

.readout-pos {
  font-family: var(--font-mono);
  font-weight: 700;
  color: var(--accent-amber);
}

.readout-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.readout-item code {
  font-family: var(--font-mono);
  color: var(--text-primary);
}
</style>
