import { onBeforeUnmount, ref, watch } from 'vue'

/**
 * Shared layer-scrubber state & `L0 -> L_max` interval animation with automatic unmount cleanup.
 */
export function useLayerScrubber(getMaxLayer, { initialLayer = 14, intervalMs = 190 } = {}) {
  const curLayer = ref(initialLayer)
  const playing = ref(false)
  let animTimer = null

  function stopAnim() {
    if (animTimer) {
      clearInterval(animTimer)
      animTimer = null
    }
    playing.value = false
  }

  function togglePlay() {
    if (playing.value) {
      stopAnim()
      return
    }
    curLayer.value = 0
    playing.value = true
    animTimer = setInterval(() => {
      const maxL = Math.max(0, Number(getMaxLayer()) || 0)
      if (curLayer.value >= maxL) {
        stopAnim()
        return
      }
      curLayer.value += 1
    }, intervalMs)
  }

  watch(
    () => Number(getMaxLayer()) || 0,
    (maxL) => {
      const clampedMax = Math.max(0, maxL)
      if (curLayer.value > clampedMax) {
        curLayer.value = clampedMax
      }
    },
  )

  onBeforeUnmount(stopAnim)

  return {
    curLayer,
    playing,
    stopAnim,
    togglePlay,
  }
}
