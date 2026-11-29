<script setup>
defineProps({
  items: {
    type: Array,
    required: true,
  },
})
</script>

<template>
  <div class="kpi-strip">
    <div
      v-for="(item, idx) in items"
      :key="idx"
      class="kpi-card"
      :style="{ '--kpi-accent': item.accent || 'var(--accent-sky)' }"
    >
      <div class="kpi-value">{{ item.value }}</div>
      <div class="kpi-label">{{ item.label }}</div>
    </div>
  </div>
</template>

<style scoped>
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
  gap: 10px;
}

.kpi-card {
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-left: 3px solid var(--kpi-accent);
  border-radius: var(--radius-sm);
  padding: 9px 12px;
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.kpi-value {
  font-family: var(--font-mono);
  font-size: 15px;
  font-weight: 700;
  color: var(--text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.kpi-label {
  font-size: 11px;
  color: var(--text-muted);
}
</style>
