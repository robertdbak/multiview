<script setup>
import { onMounted, ref } from 'vue'
import {
  bootstrapStore,
  loadLiveModel,
  pullHuggingFaceModel,
  store,
} from './composables/useCartographyStore'
import TomogramTab from './components/tabs/TomogramTab.vue'
import ShapesHelicesTab from './components/tabs/ShapesHelicesTab.vue'
import CustomProbeTab from './components/tabs/CustomProbeTab.vue'
import BookEntityTab from './components/tabs/BookEntityTab.vue'
import SentenceRadarTab from './components/tabs/SentenceRadarTab.vue'
import LongContextTab from './components/tabs/LongContextTab.vue'
import AlignmentSafetyTab from './components/tabs/AlignmentSafetyTab.vue'
import LiveTelemetryTab from './components/tabs/LiveTelemetryTab.vue'

const TABS = [
  { id: 'tomogram', label: '1. All-Layer Tomogram', component: TomogramTab },
  { id: 'alignment', label: '2. Alignment: Deception & Attack/Defense', component: AlignmentSafetyTab },
  { id: 'shapes3d', label: '3. 3D Helices, Shapes & Flow', component: ShapesHelicesTab },
  { id: 'custom', label: '4. Custom Concept Lab (2D/3D)', component: CustomProbeTab },
  { id: 'book', label: '5. Book Coreference Microscope', component: BookEntityTab },
  { id: 'radar', label: '6. Sentence Epistemic Radar', component: SentenceRadarTab },
  { id: 'longctx', label: '7. Long-Context & Pontryagin Horizon (256 → 128K)', component: LongContextTab },
  { id: 'telemetry', label: '8. Live Generation & Space Discovery', component: LiveTelemetryTab },
]

const activeTab = ref('tomogram')

onMounted(() => {
  const params = new URLSearchParams(window.location.search)
  const reqTab = params.get('tab')
  if (reqTab && TABS.some((t) => t.id === reqTab)) {
    activeTab.value = reqTab
  }
  bootstrapStore()
})
</script>

<template>
  <div class="app-shell">
    <!-- Top Header -->
    <header class="topbar">
      <div class="brand-group">
        <div class="logo-mark">🧭</div>
        <div>
          <h1 class="brand-title">LLM Cartography Workbench</h1>
          <div class="brand-tags">Zero PCA · Category-Blind · Symplectic Pontryagin · v{{ store.status.version }}</div>
        </div>

        <span class="badge" :class="store.status.live_model_loaded ? 'live' : 'sky'">
          <template v-if="store.status.live_model_loaded">
            ● LIVE {{ String(store.status.live_device).toUpperCase() }}: {{ store.status.live_model_name }} ({{
              store.status.live_n_layers
            }}
            states · {{ store.status.multiwitness_backend || 'multiwitness' }})
          </template>
          <template v-else>
            Python Backend ({{ store.status.multiwitness_backend || 'multiwitness' }}) · Load Model for Live Queries
          </template>
        </span>
      </div>

      <div class="model-controls">
        <span class="model-lbl">Model / HF Repo:</span>
        <input
          v-model="store.selectedModel"
          list="hf-model-presets"
          type="text"
          style="width: 220px"
          placeholder="Alias or org/model (e.g. Qwen/Qwen2.5-1.5B)"
        />
        <datalist id="hf-model-presets">
          <option value="Qwen2.5-0.5B">Qwen2.5-0.5B (896d · 25 states)</option>
          <option value="Qwen3.5-9B">Qwen3.5-9B (4096d · 33 states)</option>
          <option value="LFM3-1.7B">LFM3-1.7B (2048d · ShortConv+Attn)</option>
          <option value="SmolLM-135M">SmolLM-135M (576d · 31 states)</option>
          <option value="Qwen/Qwen2.5-1.5B-Instruct">HuggingFace: Qwen2.5-1.5B-Instruct</option>
          <option value="HuggingFaceTB/SmolLM2-360M-Instruct">HuggingFace: SmolLM2-360M-Instruct</option>
          <option value="meta-llama/Llama-3.2-1B-Instruct">HuggingFace: Llama-3.2-1B-Instruct</option>
        </datalist>
        <button
          type="button"
          class="btn-secondary"
          :disabled="store.pullingModel || store.loadingModel"
          title="Download snapshot from HuggingFace Hub into local cache"
          @click="pullHuggingFaceModel(store.selectedModel)"
        >
          {{ store.pullingModel ? '⏳ Pulling HF...' : '⬇ Pull HF' }}
        </button>
        <button
          type="button"
          class="btn-emerald"
          :disabled="store.loadingModel || store.pullingModel"
          @click="loadLiveModel(store.selectedModel)"
        >
          {{ store.loadingModel ? '⏳ Loading...' : '⚡ Load Live Model' }}
        </button>
      </div>
    </header>

    <!-- Navigation Tabs -->
    <nav class="tabbar">
      <button
        v-for="tab in TABS"
        :key="tab.id"
        type="button"
        class="tab-pill"
        :class="{ active: activeTab === tab.id }"
        @click="activeTab = tab.id"
      >
        {{ tab.label }}
      </button>
    </nav>

    <!-- Main View -->
    <main class="main-stage">
      <div v-if="store.bootError" class="boot-box">
        <div class="error-alert">Failed to load workbench data: {{ store.bootError }}</div>
      </div>
      <div v-else-if="!store.ready" class="boot-box">
        <span class="badge sky">Loading 28-Space All-Layer &amp; 128K Atlas…</span>
      </div>
      <KeepAlive v-else>
        <component :is="TABS.find((t) => t.id === activeTab)?.component" />
      </KeepAlive>
    </main>

    <!-- Non-blocking Toast Notification -->
    <Transition name="toast">
      <div v-if="store.toast" class="toast-banner" :class="store.toast.kind">
        {{ store.toast.message }}
      </div>
    </Transition>
  </div>
</template>

<style scoped>
.app-shell {
  height: 100vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.topbar {
  background: var(--bg-surface);
  border-bottom: 1px solid var(--border-subtle);
  padding: 10px 20px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
}

.brand-group {
  display: flex;
  align-items: center;
  gap: 11px;
  flex-wrap: wrap;
}

.logo-mark {
  width: 32px;
  height: 32px;
  border-radius: 8px;
  background: rgba(56, 189, 248, 0.12);
  border: 1px solid rgba(56, 189, 248, 0.3);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 16px;
}

.brand-title {
  margin: 0;
  font-size: 15px;
  font-weight: 700;
  color: var(--text-primary);
  letter-spacing: -0.01em;
}

.brand-tags {
  font-size: 11px;
  color: var(--text-muted);
}

.model-controls {
  display: flex;
  align-items: center;
  gap: 8px;
}

.model-lbl {
  font-size: 12px;
  color: var(--text-muted);
}

.tabbar {
  background: var(--bg-surface);
  border-bottom: 1px solid var(--border-subtle);
  padding: 6px 20px;
  display: flex;
  gap: 6px;
  overflow-x: auto;
}

.tab-pill {
  background: transparent;
  border: 1px solid transparent;
  color: var(--text-muted);
  border-radius: var(--radius-sm);
  padding: 6px 12px;
  font-size: 12.5px;
  font-weight: 550;
}

.tab-pill:hover {
  color: var(--text-primary);
  background: rgba(255, 255, 255, 0.03);
}

.tab-pill.active {
  background: rgba(56, 189, 248, 0.12);
  border-color: rgba(56, 189, 248, 0.35);
  color: var(--accent-sky);
  font-weight: 650;
}

.main-stage {
  flex: 1;
  overflow: hidden;
  position: relative;
}

.boot-box {
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
}

.toast-banner {
  position: fixed;
  right: 20px;
  bottom: 20px;
  padding: 10px 15px;
  border-radius: var(--radius-sm);
  background: var(--bg-elevated);
  border: 1px solid var(--border-strong);
  color: var(--text-primary);
  font-size: 12.5px;
  box-shadow: 0 10px 25px rgba(0, 0, 0, 0.45);
  z-index: 100;
}
.toast-banner.success {
  border-color: rgba(16, 185, 129, 0.55);
  color: #a7f3d0;
}
.toast-banner.error {
  border-color: rgba(244, 63, 94, 0.55);
  color: #fecdd3;
}

.toast-enter-active,
.toast-leave-active {
  transition: opacity 0.2s ease, transform 0.2s ease;
}
.toast-enter-from,
.toast-leave-to {
  opacity: 0;
  transform: translateY(8px);
}
</style>
