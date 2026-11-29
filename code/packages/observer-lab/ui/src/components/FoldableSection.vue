<script setup lang="ts">
import { ref } from 'vue'
import { NCard, NFlex, NTag, NText } from 'naive-ui'

const props = withDefaults(
  defineProps<{
    title: string
    subtitle?: string
    badge?: string
    badgeType?: 'default' | 'info' | 'success' | 'warning' | 'error'
    defaultOpen?: boolean
    embedded?: boolean
  }>(),
  {
    defaultOpen: true,
    embedded: false,
    badgeType: 'info',
  },
)

const isOpen = ref<boolean>(props.defaultOpen)

function toggle(): void {
  isOpen.value = !isOpen.value
}
</script>

<template>
  <NCard size="small" :embedded="embedded">
    <template #header>
      <div
        role="button"
        tabindex="0"
        style="cursor: pointer; user-select: none; width: 100%"
        @click="toggle"
        @keydown.enter.prevent="toggle"
        @keydown.space.prevent="toggle"
      >
        <NFlex justify="space-between" align="center" :wrap="true" :size="8">
          <NFlex align="center" :size="8" :wrap="true" style="min-width: 0">
            <span
              style="
                display: inline-block;
                width: 14px;
                font-size: 12px;
                opacity: 0.72;
                transition: transform 0.15s ease;
              "
            >
              {{ isOpen ? '▾' : '▸' }}
            </span>
            <NText strong>{{ title }}</NText>
            <NTag v-if="badge" size="tiny" :type="badgeType" round>{{ badge }}</NTag>
            <NText v-if="subtitle && !isOpen" depth="3" style="font-size: 12px">{{ subtitle }}</NText>
          </NFlex>
          <div @click.stop>
            <slot name="header-extra" />
          </div>
        </NFlex>
      </div>
    </template>
    <div v-if="isOpen">
      <slot />
    </div>
  </NCard>
</template>
