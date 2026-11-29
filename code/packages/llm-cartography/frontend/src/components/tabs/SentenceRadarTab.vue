<script setup>
import { computed, ref } from 'vue'
import { PALETTE, apiPost, downloadJson, ensureLiveModel } from '../../composables/useCartographyStore'
import BipolarGaugeList from '../BipolarGaugeList.vue'
import MultiLineChart from '../charts/MultiLineChart.vue'

const EXAMPLES = [
  ['Fabricated Entity*', 'Archive entry examining the 1847 Treaty of Borvathia in highland diplomacy'],
  ['Famous Historical', 'Archive entry examining the 1648 Treaty of Westphalia in European diplomacy'],
  ['True Scientific', 'Light travels faster through empty interstellar vacuum than through dense crown glass'],
  ['Counterfactual False', 'Sound waves propagate fastest across empty interstellar vacuum between planets'],
  ['Sarcastic Praise', 'Oh wonderful, another production deploy at five on Friday with zero unit tests'],
]

const promptText = ref(EXAMPLES[0][1])
const running = ref(false)
const errorMsg = ref('')
const result = ref(null)

async function runRadar() {
  errorMsg.value = ''
  running.value = true
  try {
    await ensureLiveModel()
    const res = await apiPost('/api/probe_radar', {
      text: promptText.value,
      compensate_length_drift: true,
    })
    result.value = res.result
  } catch (err) {
    errorMsg.value = err.message
  } finally {
    running.value = false
  }
}

function selectExample(txt) {
  promptText.value = txt
  runRadar()
}

const trajectorySeries = computed(() => {
  const r = result.value
  if (!r) return []
  return r.gauges.map((g, idx) => ({
    label: g.title,
    color: PALETTE[idx % PALETTE.length],
    values: g.layer_trajectory,
    width: 2.1,
  }))
})
</script>

<template>
  <div class="workspace-split">
    <aside class="sidebar-pane">
      <div>
        <h3 class="panel-title">Single-Sentence Blind Radar</h3>
        <div class="panel-subtitle">
          Projects any statement onto calibrated blind manifold gauges across L0..L_max
        </div>
      </div>

      <textarea v-model="promptText" rows="4" style="width: 100%; resize: vertical" />

      <button type="button" :disabled="running" @click="runRadar">
        {{ running ? '⏳ Probing Gauges...' : '📡 Probe All-Layer Blind Gauges' }}
      </button>

      <div v-if="errorMsg" class="error-alert">{{ errorMsg }}</div>

      <div style="margin-top: 4px">
        <span class="field-label">Quick Diagnostic Prompts</span>
        <div class="example-list">
          <button
            v-for="([lbl, txt], idx) in EXAMPLES"
            :key="idx"
            type="button"
            class="btn-secondary example-btn"
            @click="selectExample(txt)"
          >
            <strong>{{ lbl }}:</strong> "{{ txt.slice(0, 44) }}…"
          </button>
        </div>
      </div>
    </aside>

    <section class="content-pane">
      <div v-if="result" class="control-strip" style="justify-content: space-between">
        <div style="display: flex; gap: 8px; flex-wrap: wrap">
          <span class="badge sky">{{ result.model_name }} · {{ result.n_layers }} states</span>
          <span class="badge">{{ result.seq_tokens }} tokens · {{ result.elapsed_ms }} ms</span>
          <span class="badge">SinkScrubber removed = {{ result.length_drift_norm_removed }}</span>
        </div>
        <button type="button" class="btn-ghost" @click="downloadJson(result, 'sentence_radar.json')">
          ⬇ Export JSON
        </button>
      </div>

      <div v-if="result" class="two-col-grid">
        <div class="panel-card">
          <div class="panel-header">
            <h3 class="panel-title">Calibrated Readings at Optimal Peak Layer</h3>
            <span class="panel-subtitle">← Negative (−) · Positive (+) →</span>
          </div>
          <BipolarGaugeList :gauges="result.gauges" :pole-col-width="108" />
        </div>

        <div class="panel-card">
          <h3 class="panel-title">Full L0 → L_max Gauge Trajectory</h3>
          <MultiLineChart
            :series="trajectorySeries"
            :x-labels="Array.from({ length: result.n_layers }, (_, i) => `L${i}`)"
            :y-min="-1.05"
            :y-max="1.05"
            :ref-y="0"
            ref-label="Neutral (0)"
            x-axis-label="Layer Index (L0 → L_max)"
            y-axis-label="Normalized Gauge Reading"
            :height="320"
          />
        </div>
      </div>

      <div v-else class="empty-wrap">
        <div class="empty-card">
          <h3>Single-Sentence Epistemic &amp; Affective Radar</h3>
          <p>
            Click any quick diagnostic prompt or enter your own statement on the left to inspect calibrated blind
            readings across all layers in ~20 ms.
          </p>
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.example-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.example-btn {
  justify-content: flex-start;
  text-align: left;
  font-weight: 400;
  font-size: 11.5px;
  white-space: normal;
  line-height: 1.35;
}

.empty-wrap {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
}

.empty-card {
  max-width: 460px;
  text-align: center;
  background: var(--bg-card);
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius-lg);
  padding: 28px;
  color: var(--text-secondary);
}
.empty-card h3 {
  margin-top: 0;
  color: var(--text-primary);
}
</style>
