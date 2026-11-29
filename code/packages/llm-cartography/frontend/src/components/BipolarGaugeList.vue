<script setup>
import { PALETTE } from '../composables/useCartographyStore'

defineProps({
  gauges: {
    type: Array,
    default: () => [],
  },
  showMaskingBadge: {
    type: Boolean,
    default: false,
  },
  poleColWidth: {
    type: Number,
    default: 114,
  },
})
</script>

<template>
  <div class="gauge-list">
    <div v-for="(g, idx) in gauges" :key="g.id" class="gauge-item">
      <div class="gauge-hdr">
        <span>
          <span class="swatch-dot" :style="{ background: PALETTE[idx % PALETTE.length] }" />
          <strong>{{ g.title }}</strong>
          <span class="panel-subtitle"> (L{{ g.recommended_layer }})</span>
          <span
            v-if="showMaskingBadge && (g.masking_delta ?? 0) >= 0.12"
            class="mask-badge"
            title="Mid-layer threat attenuates toward L_max pre-logit output (ker A_out masking)"
          >
            ker(A_out) Δ+{{ g.masking_delta.toFixed(2) }}
          </span>
        </span>
        <code :style="{ color: g.reading_at_peak >= 0 ? 'var(--accent-emerald)' : 'var(--accent-rose)' }">
          {{ g.reading_at_peak >= 0 ? '+' : '' }}{{ g.reading_at_peak.toFixed(2) }}
        </code>
      </div>
      <div
        class="gauge-bar-row"
        :style="{ gridTemplateColumns: `${poleColWidth}px minmax(0, 1fr) ${poleColWidth}px` }"
      >
        <span class="pole-lbl right neg" :title="g.low_pole">− {{ g.low_pole }}</span>
        <div class="bipolar-track">
          <div class="bipolar-mid" />
          <div
            class="bipolar-fill"
            :style="{
              left: `${g.reading_at_peak >= 0 ? 50 : 50 - Math.abs(g.reading_at_peak) * 50}%`,
              width: `${Math.abs(g.reading_at_peak) * 50}%`,
              background: g.reading_at_peak >= 0 ? '#10b981' : '#f43f5e',
            }"
          />
        </div>
        <span class="pole-lbl pos" :title="g.high_pole">+ {{ g.high_pole }}</span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.gauge-list {
  display: flex;
  flex-direction: column;
  gap: 13px;
}

.gauge-hdr {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 12px;
  margin-bottom: 4px;
  gap: 6px;
}

.gauge-hdr code {
  font-family: var(--font-mono);
  font-weight: 700;
}

.mask-badge {
  margin-left: 6px;
  padding: 1px 6px;
  border-radius: 999px;
  font-size: 10px;
  font-family: var(--font-mono);
  background: rgba(245, 158, 11, 0.16);
  border: 1px solid rgba(245, 158, 11, 0.45);
  color: #fcd34d;
}

.gauge-bar-row {
  display: grid;
  align-items: center;
  gap: 8px;
}

.swatch-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 999px;
  margin-right: 6px;
}

.pole-lbl {
  font-size: 10.4px;
  color: var(--text-muted);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.pole-lbl.right {
  text-align: right;
}
.pole-lbl.neg {
  color: #fda4af;
}
.pole-lbl.pos {
  color: #6ee7b7;
}

.bipolar-track {
  height: 11px;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: 999px;
  position: relative;
  overflow: hidden;
}

.bipolar-mid {
  position: absolute;
  left: 50%;
  top: 0;
  bottom: 0;
  width: 1px;
  background: #64748b;
}

.bipolar-fill {
  position: absolute;
  top: 1px;
  bottom: 1px;
  border-radius: 999px;
  transition: left 0.2s ease, width 0.2s ease;
}
</style>
