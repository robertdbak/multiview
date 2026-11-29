<script setup>
import { computed } from 'vue'

const props = defineProps({
  groups: { type: Array, required: true },
  bars: { type: Array, required: true },
  yMax: { type: Number, default: 100 },
  unit: { type: String, default: '%' },
  height: { type: Number, default: 280 },
})

const W = 520
const H = computed(() => props.height)
const padL = 44
const padR = 16
const padT = 22
const padB = 30
const plotW = W - padL - padR
const plotH = computed(() => H.value - padT - padB)

const yTicks = computed(() => [0, 0.25, 0.5, 0.75, 1].map((f) => f * props.yMax))

const layout = computed(() => {
  const nG = Math.max(1, props.groups.length)
  const nB = Math.max(1, props.bars.length)
  const gw = plotW / nG
  const bw = Math.min(34, (gw * 0.72) / nB)
  return props.groups.map((gName, gIdx) => {
    const cx = padL + (gIdx + 0.5) * gw
    const items = props.bars.map((b, bIdx) => {
      const raw = Number(b.values[gIdx] ?? 0)
      const h = Math.max(1.5, (Math.min(props.yMax, raw) / Math.max(1e-6, props.yMax)) * plotH.value)
      const x = cx + (bIdx - nB / 2) * (bw + 4) + 2
      return {
        label: b.label,
        color: b.color,
        raw,
        x,
        y: padT + plotH.value - h,
        w: bw,
        h,
      }
    })
    return { gName, cx, items }
  })
})
</script>

<template>
  <div class="bar-chart-wrap">
    <div class="legend-bar">
      <span v-for="b in bars" :key="b.label" class="legend-pill">
        <span class="swatch" :style="{ background: b.color }" />
        {{ b.label }}
      </span>
    </div>

    <svg :viewBox="`0 0 ${W} ${H}`" class="bar-svg">
      <g v-for="(yv, idx) in yTicks" :key="idx">
        <line
          :x1="padL"
          :y1="padT + plotH - (yv / yMax) * plotH"
          :x2="padL + plotW"
          :y2="padT + plotH - (yv / yMax) * plotH"
          stroke="#1c2840"
          stroke-width="1"
        />
        <text
          :x="padL - 6"
          :y="padT + plotH - (yv / yMax) * plotH + 3.5"
          text-anchor="end"
          class="tick-lbl"
        >
          {{ Math.round(yv) }}{{ unit }}
        </text>
      </g>

      <g v-for="grp in layout" :key="grp.gName">
        <g v-for="it in grp.items" :key="it.label">
          <rect :x="it.x" :y="it.y" :width="it.w" :height="it.h" :fill="it.color" rx="3" />
          <text :x="it.x + it.w / 2" :y="it.y - 4" text-anchor="middle" class="val-lbl">
            {{ it.raw.toFixed(1) }}{{ unit }}
          </text>
        </g>
        <text :x="grp.cx" :y="H - 9" text-anchor="middle" class="grp-lbl">
          {{ grp.gName }}
        </text>
      </g>
    </svg>
  </div>
</template>

<style scoped>
.bar-chart-wrap {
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
  display: inline-flex;
  align-items: center;
  gap: 5px;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: 999px;
  padding: 3px 9px;
  font-size: 11px;
  color: var(--text-secondary);
}

.swatch {
  width: 8px;
  height: 8px;
  border-radius: 999px;
}

.bar-svg {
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

.val-lbl {
  font-family: var(--font-mono);
  font-size: 8.8px;
  fill: var(--text-secondary);
}

.grp-lbl {
  font-size: 10.5px;
  font-weight: 600;
  fill: var(--text-secondary);
}
</style>
