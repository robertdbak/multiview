<script setup>
import { computed, ref } from 'vue'
import { PALETTE } from '../../composables/useCartographyStore'

const props = defineProps({
  xs: { type: Array, default: () => [] },
  ys: { type: Array, default: () => [] },
  cls: { type: Array, default: () => [] },
  classLabels: { type: Array, default: () => [] },
  pointKinds: { type: Array, default: () => [] },
  connectRing: { type: Boolean, default: false },
  highlightIdx: { type: Number, default: -1 },
})

const emit = defineEmits(['hover'])
const hoveredIdx = ref(-1)

const W = 500
const H = 330
const pad = 34

const bounds = computed(() => {
  if (!props.xs.length) return { xmin: -2.5, xmax: 2.5, ymin: -2.5, ymax: 2.5 }
  return {
    xmin: Math.min(...props.xs, -2.0) - 0.3,
    xmax: Math.max(...props.xs, 2.0) + 0.3,
    ymin: Math.min(...props.ys, -2.0) - 0.3,
    ymax: Math.max(...props.ys, 2.0) + 0.3,
  }
})

function xMap(v) {
  const { xmin, xmax } = bounds.value
  return pad + ((v - xmin) / Math.max(1e-6, xmax - xmin)) * (W - 2 * pad)
}

function yMap(v) {
  const { ymin, ymax } = bounds.value
  return H - pad - ((v - ymin) / Math.max(1e-6, ymax - ymin)) * (H - 2 * pad)
}

const points = computed(() =>
  props.xs.map((x, idx) => {
    const c = props.cls[idx] ?? 0
    const kind = props.pointKinds[idx] || 'circle'
    return {
      idx,
      cx: xMap(x),
      cy: yMap(props.ys[idx]),
      c,
      kind,
      color: PALETTE[c % PALETTE.length],
    }
  }),
)

const centroids = computed(() => {
  const groups = new Map()
  points.value.forEach((pt) => {
    if (!groups.has(pt.c)) groups.set(pt.c, [])
    groups.get(pt.c).push(pt)
  })
  return Array.from(groups.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([c, arr]) => {
      const cx = arr.reduce((s, p) => s + p.cx, 0) / arr.length
      const cy = arr.reduce((s, p) => s + p.cy, 0) / arr.length
      return {
        c,
        cx,
        cy,
        color: PALETTE[c % PALETTE.length],
        label: props.classLabels[c] ?? `Class ${c + 1}`,
      }
    })
})

const ringPath = computed(() => {
  if (!props.connectRing || centroids.value.length < 4) return ''
  const pts = centroids.value.map((ct) => `${ct.cx.toFixed(1)},${ct.cy.toFixed(1)}`)
  return `M ${pts.join(' L ')} Z`
})

function onPointEnter(idx) {
  hoveredIdx.value = idx
  emit('hover', idx)
}

function onSvgLeave() {
  hoveredIdx.value = -1
  emit('hover', -1)
}

function isHighlighted(idx) {
  return hoveredIdx.value === idx || props.highlightIdx === idx
}
</script>

<template>
  <div class="scatter-wrap">
    <div v-if="centroids.length" class="legend-pills">
      <span v-for="ct in centroids" :key="ct.c" class="legend-chip">
        <span class="dot" :style="{ background: ct.color }" />
        {{ ct.label }}
      </span>
    </div>

    <svg :viewBox="`0 0 ${W} ${H}`" class="scatter-svg" @mouseleave="onSvgLeave">
      <!-- Origin Crosshair -->
      <line :x1="pad" :y1="yMap(0)" :x2="W - pad" :y2="yMap(0)" stroke="#1e293b" stroke-width="1" />
      <line :x1="xMap(0)" :y1="pad" :x2="xMap(0)" :y2="H - pad" stroke="#1e293b" stroke-width="1" />

      <!-- Optional Phase Ring Polygon -->
      <path v-if="ringPath" :d="ringPath" fill="none" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="4 3" />

      <!-- Sample Points (`triangle` for non-name pronoun/role/quote mentions, `circle` for standard/names) -->
      <template v-for="pt in points" :key="pt.idx">
        <circle
          v-if="isHighlighted(pt.idx)"
          :cx="pt.cx"
          :cy="pt.cy"
          r="10.5"
          fill="none"
          :stroke="pt.color"
          stroke-width="2"
          stroke-opacity="0.85"
        />
        <polygon
          v-if="pt.kind === 'triangle'"
          :points="`${pt.cx},${pt.cy - (isHighlighted(pt.idx) ? 7.8 : 5.8)} ${pt.cx + (isHighlighted(pt.idx) ? 7.0 : 5.2)},${pt.cy + (isHighlighted(pt.idx) ? 5.6 : 4.2)} ${pt.cx - (isHighlighted(pt.idx) ? 7.0 : 5.2)},${pt.cy + (isHighlighted(pt.idx) ? 5.6 : 4.2)}`"
          :fill="pt.color"
          :fill-opacity="isHighlighted(pt.idx) ? 1 : 0.9"
          stroke="#f8fafc"
          stroke-width="0.9"
          class="pt-node"
          @mouseenter="onPointEnter(pt.idx)"
        />
        <circle
          v-else
          :cx="pt.cx"
          :cy="pt.cy"
          :r="isHighlighted(pt.idx) ? 6.8 : 4.6"
          :fill="pt.color"
          :fill-opacity="isHighlighted(pt.idx) ? 1 : 0.72"
          stroke="#090d16"
          stroke-width="0.9"
          class="pt-node"
          @mouseenter="onPointEnter(pt.idx)"
        />
      </template>

      <!-- Class Centroid Diamonds -->
      <polygon
        v-for="ct in centroids"
        :key="`c-${ct.c}`"
        :points="`${ct.cx},${ct.cy - 8} ${ct.cx + 8},${ct.cy} ${ct.cx},${ct.cy + 8} ${ct.cx - 8},${ct.cy}`"
        :fill="ct.color"
        stroke="#f8fafc"
        stroke-width="1.5"
        class="centroid-node"
      />

      <text :x="W / 2" :y="H - 8" text-anchor="middle" class="axis-caption">Blind Plane Axis 1 (σ)</text>
      <text
        :x="13"
        :y="H / 2"
        text-anchor="middle"
        :transform="`rotate(-90 13 ${H / 2})`"
        class="axis-caption"
      >
        Blind Plane Axis 2 (σ)
      </text>
    </svg>
  </div>
</template>

<style scoped>
.scatter-wrap {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.legend-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.legend-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 999px;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  font-size: 11px;
  color: var(--text-secondary);
}

.dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
}

.scatter-svg {
  width: 100%;
  height: auto;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
}

.pt-node,
.centroid-node {
  transition: cx 0.16s ease, cy 0.16s ease, r 0.1s ease;
  cursor: crosshair;
}

.axis-caption {
  font-size: 10px;
  fill: var(--text-muted);
}
</style>
