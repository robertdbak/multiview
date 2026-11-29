<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { PALETTE } from '../../composables/useCartographyStore'

const props = defineProps({
  points: { type: Array, default: () => [] }, // [{ x, y, z, cls?, color?, label?, detail?, milestone? }]
  curvePoints: { type: Array, default: () => [] }, // [{ x, y, z, label?, milestone? }] ordered 3D ribbon/helix
  closeSpine: { type: Boolean, default: false },
  spinePoints: { type: Array, default: () => [] }, // optional coarse centroid spine (for CustomProbeTab)
  errorVectors: { type: Array, default: () => [] }, // [{ x, y, z, dx, dy, dz, color, label? }] scaled by errorScale
  errorScale: { type: Number, default: 1.0 },
  bgPoints: { type: Array, default: () => [] },
  conormals: { type: Array, default: () => [] },
  classLabels: { type: Array, default: () => [] },
  showFloorShadow: { type: Boolean, default: true },
  autoRotateDefault: { type: Boolean, default: true },
  height: { type: Number, default: 410 },
})

const emit = defineEmits(['hover'])

const yaw = ref(-0.34)
const pitch = ref(0.38)
const zoom = ref(1.08)
const autoSpin = ref(props.autoRotateDefault)
const dragging = ref(false)
const hoveredKey = ref(null)
let lastX = 0
let lastY = 0
let rafId = null
let spinPhase = 0

function tickSpin() {
  if (autoSpin.value && !dragging.value) {
    if (props.closeSpine) {
      yaw.value += 0.0055
    } else {
      // Gentle +-26 deg stereo parallax orbit around optimal side-3/4 view so corkscrews NEVER turn end-on!
      spinPhase += 0.016
      yaw.value = -0.34 + 0.44 * Math.sin(spinPhase)
      pitch.value = 0.38 + 0.1 * Math.cos(spinPhase * 0.7)
    }
  }
  rafId = requestAnimationFrame(tickSpin)
}

onMounted(() => {
  rafId = requestAnimationFrame(tickSpin)
})

onBeforeUnmount(() => {
  if (rafId) cancelAnimationFrame(rafId)
})

function resetCamera() {
  spinPhase = 0
  yaw.value = -0.34
  pitch.value = 0.38
  zoom.value = 1.08
}

function onPointerDown(ev) {
  dragging.value = true
  lastX = ev.clientX
  lastY = ev.clientY
}

function onPointerMove(ev) {
  if (!dragging.value) return
  const dx = ev.clientX - lastX
  const dy = ev.clientY - lastY
  lastX = ev.clientX
  lastY = ev.clientY
  yaw.value += dx * 0.009
  pitch.value = Math.max(-1.38, Math.min(1.38, pitch.value + dy * 0.009))
}

function onPointerUp() {
  dragging.value = false
}

function onWheel(ev) {
  ev.preventDefault()
  zoom.value = Math.max(0.45, Math.min(2.8, zoom.value * (ev.deltaY < 0 ? 1.08 : 0.92)))
}

function turboColor(t) {
  const c = Math.max(0, Math.min(1, t))
  const hue = Math.round(255 - c * 225) // 255 (violet-blue) -> 185 (cyan) -> 130 (emerald) -> 45 (gold) -> 30 (amber)
  return `hsl(${hue}, 88%, 62%)`
}

const W = 580
const H = computed(() => props.height)

const activeCurve = computed(() => {
  if (props.curvePoints.length >= 2) return props.curvePoints
  if (props.spinePoints.length >= 2) return props.spinePoints
  return []
})

const sceneBounds = computed(() => {
  let maxHoriz = 1.35
  let maxZAbs = 1.05
  let minZ = -1.1
  const visit = (x, y, z) => {
    const rh = Math.hypot(x, y)
    if (rh > maxHoriz) maxHoriz = rh
    if (Math.abs(z) > maxZAbs) maxZAbs = Math.abs(z)
    if (z < minZ) minZ = z
  }
  activeCurve.value.forEach((p) => visit(p.x, p.y, p.z))
  props.points.forEach((p) => visit(p.x, p.y, p.z))
  props.errorVectors.forEach((e) => {
    visit(e.x + props.errorScale * e.dx, e.y + props.errorScale * e.dy, e.z + props.errorScale * e.dz)
  })
  const scW = (W * 0.41) / maxHoriz
  const scH = (H.value * 0.36) / Math.max(maxZAbs, maxHoriz * 0.52)
  return {
    scale: Math.min(scW, scH) * zoom.value,
    floorY: Math.min(-1.35, minZ - 0.52),
    gridHalfX: Math.max(1.6, maxHoriz * 1.06),
    gridHalfY: Math.max(1.4, Math.min(maxHoriz, 1.85)),
  }
})

function project3D(x, y, z) {
  const cy = Math.cos(yaw.value)
  const sy = Math.sin(yaw.value)
  const cp = Math.cos(pitch.value)
  const sp = Math.sin(pitch.value)

  const x1 = x * cy - y * sy
  const z1 = x * sy + y * cy
  const y2 = z * cp - z1 * sp
  const depth = z * sp + z1 * cp

  const fov = 9.2
  const persp = fov / Math.max(2.6, fov + depth * 0.3)
  const sc = sceneBounds.value.scale * persp
  return {
    sx: W * 0.5 + x1 * sc,
    sy: H.value * 0.48 - y2 * sc,
    depth,
    persp,
  }
}

const floorGridLines = computed(() => {
  const { floorY, gridHalfX, gridHalfY } = sceneBounds.value
  const lines = []
  const steps = [-1, -0.5, 0, 0.5, 1]
  steps.forEach((f, idx) => {
    const vy = f * gridHalfY
    const vx = f * gridHalfX
    const a1 = project3D(-gridHalfX, vy, floorY)
    const a2 = project3D(gridHalfX, vy, floorY)
    const b1 = project3D(vx, -gridHalfY, floorY)
    const b2 = project3D(vx, gridHalfY, floorY)
    lines.push({ key: `gx-${idx}`, x1: a1.sx, y1: a1.sy, x2: a2.sx, y2: a2.sy })
    lines.push({ key: `gy-${idx}`, x1: b1.sx, y1: b1.sy, x2: b2.sx, y2: b2.sy })
  })
  return lines
})

const milestoneTethers = computed(() => {
  if (!props.showFloorShadow || activeCurve.value.length < 2) return []
  const fy = sceneBounds.value.floorY
  return activeCurve.value
    .filter((p) => p.milestone)
    .map((p, idx) => {
      const top = project3D(p.x, p.y, p.z)
      const bot = project3D(p.x, p.y, fy)
      return { key: `teth-${idx}`, x1: top.sx, y1: top.sy, x2: bot.sx, y2: bot.sy }
    })
})

const floorShadowPath = computed(() => {
  if (!props.showFloorShadow || activeCurve.value.length < 2) return ''
  const fy = sceneBounds.value.floorY
  const pts = activeCurve.value.map((p) => {
    const pr = project3D(p.x, p.y, fy)
    return `${pr.sx.toFixed(1)},${pr.sy.toFixed(1)}`
  })
  return `M ${pts.join(' L ')}${props.closeSpine ? ' Z' : ''}`
})

// Unified depth-sorted Painter's queue: tube segments + outgoing error stalks + points!
const paintersQueue = computed(() => {
  const items = []
  const curve = activeCurve.value
  const nC = curve.length

  // 1. 3D Occluding Tube Segments (`s(u) -> s(u+1)`)
  if (nC >= 2) {
    const projC = curve.map((p) => project3D(p.x, p.y, p.z))
    const segCount = props.closeSpine ? nC : nC - 1
    for (let i = 0; i < segCount; i++) {
      const j = (i + 1) % nC
      const p0 = projC[i]
      const p1 = projC[j]
      const avgDepth = 0.5 * (p0.depth + p1.depth)
      const avgPersp = 0.5 * (p0.persp + p1.persp)
      items.push({
        type: 'tube',
        key: `seg-${i}`,
        depth: avgDepth,
        x1: p0.sx,
        y1: p0.sy,
        x2: p1.sx,
        y2: p1.sy,
        width: Math.max(2.4, Math.min(5.2, 3.7 * avgPersp)),
        color: curve[i].color || turboColor(i / Math.max(1, nC - 1)),
      })
    }
  }

  // 2. Outgoing Observer-Private Error Stalks (`s(w) -> s(w) + t * eps_m(w)`)
  if (props.errorScale > 0.005 && props.errorVectors.length) {
    props.errorVectors.forEach((ev, idx) => {
      const tx = ev.x + props.errorScale * ev.dx
      const ty = ev.y + props.errorScale * ev.dy
      const tz = ev.z + props.errorScale * ev.dz
      const p0 = project3D(ev.x, ev.y, ev.z)
      const p1 = project3D(tx, ty, tz)
      items.push({
        type: 'err',
        key: `err-${idx}`,
        depth: 0.5 * (p0.depth + p1.depth),
        x1: p0.sx,
        y1: p0.sy,
        x2: p1.sx,
        y2: p1.sy,
        rTip: Math.max(2.0, 2.8 * p1.persp),
        color: ev.color || '#38bdf8',
        raw: ev,
      })
    })
  }

  // 3. Optional Conormals
  props.conormals.slice(0, 70).forEach((cn, idx) => {
    const nrm = Math.max(1e-6, Math.hypot(cn.dx, cn.dy, cn.dz))
    const p0 = project3D(cn.x, cn.y, cn.z)
    const p1 = project3D(cn.x + (cn.dx / nrm) * 0.55, cn.y + (cn.dy / nrm) * 0.55, cn.z + (cn.dz / nrm) * 0.55)
    items.push({
      type: 'conormal',
      key: `cn-${idx}`,
      depth: p0.depth,
      x1: p0.sx,
      y1: p0.sy,
      x2: p1.sx,
      y2: p1.sy,
    })
  })

  // 4. Curve Milestone / Vertex Spheres
  if (nC >= 2) {
    curve.forEach((cp, idx) => {
      const pr = project3D(cp.x, cp.y, cp.z)
      items.push({
        type: 'node',
        key: `cnode-${idx}`,
        depth: pr.depth - 0.02,
        sx: pr.sx,
        sy: pr.sy,
        r: cp.milestone ? Math.max(4.2, 5.4 * pr.persp) : Math.max(2.3, 3.1 * pr.persp),
        color: cp.color || turboColor(idx / Math.max(1, nC - 1)),
        milestone: Boolean(cp.milestone),
        tag: cp.milestone ? cp.label : '',
        raw: { label: cp.label || `#${idx}`, detail: cp.detail || `(${cp.x.toFixed(2)}, ${cp.y.toFixed(2)}, ${cp.z.toFixed(2)})`, idx },
      })
    })
  }

  // 5. Standalone Cloud Points (for un-connected clouds or CustomProbeTab)
  props.points.forEach((pt, idx) => {
    const pr = project3D(pt.x, pt.y, pt.z)
    const c = pt.cls ?? 0
    items.push({
      type: 'node',
      key: `pt-${idx}`,
      depth: pr.depth,
      sx: pr.sx,
      sy: pr.sy,
      r: Math.max(3.2, Math.min(6.4, 4.6 * pr.persp)),
      color: pt.color || (pt.cls !== undefined ? PALETTE[Math.abs(c) % PALETTE.length] : turboColor(idx / Math.max(1, props.points.length - 1))),
      milestone: Boolean(pt.milestone),
      tag: pt.milestone ? pt.label : '',
      raw: pt,
    })
  })

  items.sort((a, b) => b.depth - a.depth)
  return items
})

const milestoneBadges = computed(() =>
  paintersQueue.value.filter((it) => it.type === 'node' && it.milestone && it.tag),
)

const legendItems = computed(() =>
  props.classLabels.slice(0, 8).map((lbl, idx) => ({
    label: lbl,
    color: typeof lbl === 'object' ? lbl.color : PALETTE[idx % PALETTE.length],
    text: typeof lbl === 'object' ? lbl.label : lbl,
  })),
)

function onHoverItem(it) {
  hoveredKey.value = it.key
  if (it.raw) emit('hover', it.raw)
}
</script>

<template>
  <div class="cloud3d-wrap">
    <div class="cloud3d-toolbar">
      <div class="legend-chips">
        <span v-for="(lg, idx) in legendItems" :key="idx" class="chip">
          <span class="dot" :style="{ background: lg.color }" />
          {{ lg.text }}
        </span>
        <span v-if="!legendItems.length && activeCurve.length >= 2" class="grad-pill">
          <span>Start</span>
          <span class="grad-bar" />
          <span>End of Progression</span>
        </span>
      </div>
      <div class="cam-btns">
        <button type="button" class="btn-ghost" @click="autoSpin = !autoSpin">
          {{ autoSpin ? '⏸ Pause Spin' : '⟳ Auto-Spin' }}
        </button>
        <button type="button" class="btn-ghost" @click="resetCamera">Reset View</button>
      </div>
    </div>

    <svg
      :viewBox="`0 0 ${W} ${H}`"
      class="cloud3d-svg"
      @mousedown="onPointerDown"
      @mousemove="onPointerMove"
      @mouseup="onPointerUp"
      @mouseleave="
        onPointerUp();
        hoveredKey = null
      "
      @wheel="onWheel"
    >
      <defs>
        <radialGradient id="stageGlow" cx="50%" cy="46%" r="58%">
          <stop offset="0%" stop-color="#19294b" stop-opacity="0.52" />
          <stop offset="100%" stop-color="#090d16" stop-opacity="0" />
        </radialGradient>
      </defs>

      <rect :width="W" :height="H" fill="url(#stageGlow)" />

      <!-- 3D Perspective Floor Grid -->
      <g opacity="0.45">
        <line
          v-for="ln in floorGridLines"
          :key="ln.key"
          :x1="ln.x1"
          :y1="ln.y1"
          :x2="ln.x2"
          :y2="ln.y2"
          stroke="#243554"
          stroke-width="1"
        />
      </g>

      <!-- Floor Drop-Shadow of the 3D Helix / Curve -->
      <path
        v-if="floorShadowPath"
        :d="floorShadowPath"
        fill="none"
        stroke="#1e293b"
        stroke-width="4.5"
        stroke-opacity="0.88"
        stroke-linecap="round"
        stroke-linejoin="round"
      />

      <!-- Vertical Milestone Tethers to Floor Shadow -->
      <g opacity="0.38">
        <line
          v-for="th in milestoneTethers"
          :key="th.key"
          :x1="th.x1"
          :y1="th.y1"
          :x2="th.x2"
          :y2="th.y2"
          stroke="#64748b"
          stroke-width="1"
          stroke-dasharray="2.5 3"
        />
      </g>

      <!-- Unified Depth-Sorted 3D Tubes, Error Vectors & Nodes -->
      <template v-for="it in paintersQueue" :key="it.key">
        <!-- Occluding 3D Tube Segment (dark casing + bright core + specular glint so front coils cut cleanly over back coils!) -->
        <g v-if="it.type === 'tube'">
          <line
            :x1="it.x1"
            :y1="it.y1"
            :x2="it.x2"
            :y2="it.y2"
            stroke="#080c15"
            :stroke-width="it.width + 3.2"
            stroke-linecap="round"
          />
          <line
            :x1="it.x1"
            :y1="it.y1"
            :x2="it.x2"
            :y2="it.y2"
            :stroke="it.color"
            :stroke-width="it.width + 0.6"
            stroke-linecap="round"
          />
          <line
            :x1="it.x1"
            :y1="it.y1"
            :x2="it.x2"
            :y2="it.y2"
            stroke="#ffffff"
            stroke-opacity="0.32"
            :stroke-width="Math.max(0.8, it.width * 0.24)"
            stroke-linecap="round"
          />
        </g>

        <!-- Outgoing Observer-Private Error Stalk -->
        <g v-else-if="it.type === 'err'" opacity="0.82">
          <line
            :x1="it.x1"
            :y1="it.y1"
            :x2="it.x2"
            :y2="it.y2"
            :stroke="it.color"
            stroke-width="1.35"
          />
          <circle :cx="it.x2" :cy="it.y2" :r="it.rTip" :fill="it.color" stroke="#090d16" stroke-width="0.6" />
        </g>

        <!-- 90-deg Monge Conormal -->
        <line
          v-else-if="it.type === 'conormal'"
          :x1="it.x1"
          :y1="it.y1"
          :x2="it.x2"
          :y2="it.y2"
          stroke="#fbbf24"
          stroke-width="1.2"
          stroke-opacity="0.7"
        />

        <!-- 3D Sphere / Milestone Vertex -->
        <circle
          v-else-if="it.type === 'node'"
          :cx="it.sx"
          :cy="it.sy"
          :r="hoveredKey === it.key ? it.r + 2.5 : it.r"
          :fill="it.color"
          :stroke="it.milestone ? '#f8fafc' : '#090d16'"
          :stroke-width="it.milestone ? 1.4 : 0.8"
          class="pt3d"
          @mouseenter="onHoverItem(it)"
        />
      </template>

      <!-- Crisp Milestone Callout Labels on Coils -->
      <g v-for="mb in milestoneBadges" :key="`lbl-${mb.key}`" pointer-events="none">
        <text :x="mb.sx + 7" :y="mb.sy - 5" class="milestone-lbl">{{ mb.tag }}</text>
      </g>

      <text :x="14" :y="H - 11" class="drag-hint">Drag anywhere to orbit 3D · Scroll to zoom</text>
    </svg>
  </div>
</template>

<style scoped>
.cloud3d-wrap {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.cloud3d-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.legend-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}

.chip {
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

.grad-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 11px;
  color: var(--text-secondary);
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  padding: 2px 9px;
  border-radius: 999px;
}

.grad-bar {
  width: 72px;
  height: 7px;
  border-radius: 999px;
  background: linear-gradient(90deg, hsl(255, 88%, 62%), hsl(185, 88%, 62%), hsl(125, 88%, 62%), hsl(40, 88%, 62%));
}

.cam-btns {
  display: flex;
  gap: 6px;
}

.cloud3d-svg {
  width: 100%;
  height: auto;
  background: #080c15;
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  cursor: grab;
  user-select: none;
}
.cloud3d-svg:active {
  cursor: grabbing;
}

.pt3d {
  cursor: crosshair;
}

.milestone-lbl {
  font-family: var(--font-mono);
  font-size: 10px;
  font-weight: 700;
  fill: #f8fafc;
  paint-order: stroke;
  stroke: #090d16;
  stroke-width: 3px;
}

.drag-hint {
  font-size: 10.5px;
  fill: var(--text-muted);
}
</style>
