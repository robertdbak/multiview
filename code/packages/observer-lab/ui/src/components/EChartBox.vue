<script setup lang="ts">
import * as echarts from 'echarts'
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'

const props = withDefaults(
  defineProps<{
    option: echarts.EChartsCoreOption
    height?: string
    dark?: boolean
  }>(),
  { height: '320px', dark: false },
)

const elRef = ref<HTMLDivElement | null>(null)
let chart: echarts.ECharts | null = null
let ro: ResizeObserver | null = null

function initChart(): void {
  if (!elRef.value) return
  if (chart) {
    chart.dispose()
    chart = null
  }
  chart = echarts.init(elRef.value, props.dark ? 'dark' : undefined, { renderer: 'canvas' })
  chart.setOption({ backgroundColor: 'transparent', ...props.option }, true)
}

onMounted(() => {
  initChart()
  if (elRef.value && typeof ResizeObserver !== 'undefined') {
    ro = new ResizeObserver(() => chart?.resize())
    ro.observe(elRef.value)
  }
})

watch(
  () => props.option,
  (opt) => {
    if (!chart) initChart()
    else chart.setOption({ backgroundColor: 'transparent', ...opt }, true)
  },
  { deep: true },
)

watch(
  () => props.dark,
  () => initChart(),
)

onBeforeUnmount(() => {
  ro?.disconnect()
  chart?.dispose()
  chart = null
})
</script>

<template>
  <div ref="elRef" :style="{ width: '100%', height: props.height }" />
</template>
