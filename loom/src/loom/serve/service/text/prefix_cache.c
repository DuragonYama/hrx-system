// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/prefix_cache.h"

#include <string.h>

#include "loom/serve/service/text/retention.h"

iree_status_t loom_serve_text_prefix_cache_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_prefix_cache_t* out_cache) {
  *out_cache = (loom_serve_text_prefix_cache_t){
      .host_allocator = host_allocator, .capacity = capacity};
  if (!capacity) {
    return iree_ok_status();
  }
  return iree_allocator_malloc_array(host_allocator, capacity,
                                     sizeof(*out_cache->entries),
                                     (void**)&out_cache->entries);
}

void loom_serve_text_prefix_cache_reset(loom_serve_text_prefix_cache_t* cache,
                                        iree_status_code_t terminal_code) {
  for (iree_host_size_t i = 0; cache->entries && i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (terminal_code == IREE_STATUS_OK) {
      loom_serve_text_checkpoint_release(entry->state);
    }
    iree_allocator_free(cache->host_allocator, entry->tokens);
    iree_allocator_free(cache->host_allocator, entry->media_spans);
    memset(entry, 0, sizeof(*entry));
  }
  cache->count = 0;
}

void loom_serve_text_prefix_cache_deinitialize(
    loom_serve_text_prefix_cache_t* cache) {
  iree_allocator_free(cache->host_allocator, cache->entries);
  memset(cache, 0, sizeof(*cache));
}

static bool loom_serve_text_prefix_cache_media_matches(
    const loom_serve_text_prefix_entry_t* entry,
    const loom_serve_text_chat_t* chat,
    const loom_serve_text_media_span_t* media_spans,
    iree_host_size_t media_span_count) {
  iree_host_size_t matched = 0;
  for (iree_host_size_t i = 0; i < media_span_count; ++i) {
    const loom_serve_text_media_span_t* span = &media_spans[i];
    if ((iree_host_size_t)span->input_offset >= entry->count) {
      break;
    }
    if (matched >= entry->media_span_count) {
      return false;
    }
    const loom_serve_text_prefix_media_span_t* expected =
        &entry->media_spans[matched];
    const iree_host_size_t consumed =
        iree_min((iree_host_size_t)span->input_count,
                 entry->count - (iree_host_size_t)span->input_offset);
    if (span->input_offset != expected->input_offset ||
        consumed != expected->consumed_count || !chat ||
        span->projection_index >= chat->projections.count ||
        memcmp(chat->projections.values[span->projection_index]
                   .identity_digest.bytes,
               expected->identity_digest.bytes,
               sizeof(expected->identity_digest.bytes)) != 0) {
      return false;
    }
    ++matched;
  }
  return matched == entry->media_span_count;
}

static iree_status_t loom_serve_text_prefix_cache_media_copy(
    const loom_serve_text_chat_t* chat, iree_host_size_t count,
    const loom_serve_text_media_span_t* media_spans,
    iree_host_size_t media_span_count, iree_allocator_t host_allocator,
    loom_serve_text_prefix_media_span_t** out_spans,
    iree_host_size_t* out_count) {
  *out_spans = NULL;
  *out_count = 0;
  iree_host_size_t intersecting = 0;
  for (iree_host_size_t i = 0; i < media_span_count; ++i) {
    if ((iree_host_size_t)media_spans[i].input_offset >= count) {
      break;
    }
    ++intersecting;
  }
  if (!intersecting) {
    return iree_ok_status();
  }
  loom_serve_text_prefix_media_span_t* copy = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, intersecting, sizeof(*copy), (void**)&copy));
  for (iree_host_size_t i = 0; i < intersecting; ++i) {
    const loom_serve_text_media_span_t* span = &media_spans[i];
    if (!chat || span->projection_index >= chat->projections.count) {
      iree_allocator_free(host_allocator, copy);
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "prefix media span projection index out of bounds");
    }
    copy[i] = (loom_serve_text_prefix_media_span_t){
        .input_offset = span->input_offset,
        .consumed_count = (uint32_t)iree_min(
            (iree_host_size_t)span->input_count,
            count - (iree_host_size_t)span->input_offset),
        .identity_digest =
            chat->projections.values[span->projection_index].identity_digest,
    };
  }
  *out_spans = copy;
  *out_count = intersecting;
  return iree_ok_status();
}

loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens,
    const loom_serve_text_media_span_t* media_spans,
    iree_host_size_t media_span_count) {
  loom_serve_text_prefix_entry_t* selected = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (entry->state && entry->count < count &&
        (!selected || entry->count > selected->count) &&
        loom_serve_text_prefix_cache_media_matches(entry, chat, media_spans,
                                                   media_span_count) &&
        !memcmp(entry->tokens, tokens, entry->count * sizeof(*tokens))) {
      selected = entry;
    }
  }
  return selected;
}

void loom_serve_text_prefix_cache_touch(loom_serve_text_prefix_cache_t* cache,
                                        loom_serve_text_prefix_entry_t* entry) {
  entry->serial = ++cache->serial;
}

void loom_serve_text_prefix_cache_release(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry) {
  loom_serve_text_checkpoint_release(entry->state);
  iree_allocator_free(cache->host_allocator, entry->tokens);
  iree_allocator_free(cache->host_allocator, entry->media_spans);
  memset(entry, 0, sizeof(*entry));
  --cache->count;
}

static bool loom_serve_text_prefix_cache_eligible(
    const loom_serve_text_prefix_entry_t* entry,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  return entry->state && !entry->pending && entry != protected_entry;
}

void loom_serve_text_prefix_cache_select_reclaimable(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    const loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (loom_serve_text_prefix_cache_eligible(entry, protected_entry)) {
      loom_serve_text_retention_add_checkpoint(entry->state);
    }
  }
}

// Eviction priority tier: reclaim routine chunk frontiers (0) before active
// conversation tails (1), and preserve shared system-prompt frontiers (2)
// longest. Within a tier, evict the least-recently-used entry.
static uint8_t loom_serve_text_prefix_cache_tier(
    const loom_serve_text_prefix_entry_t* entry) {
  if (entry->shared) {
    return 2;
  }
  return entry->tail ? 1 : 0;
}

static loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_oldest(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  loom_serve_text_prefix_entry_t* oldest = NULL;
  uint8_t oldest_tier = 3;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (!loom_serve_text_prefix_cache_eligible(entry, protected_entry)) {
      continue;
    }
    const uint8_t tier = loom_serve_text_prefix_cache_tier(entry);
    if (!oldest || tier < oldest_tier ||
        (tier == oldest_tier && entry->serial < oldest->serial)) {
      oldest = entry;
      oldest_tier = tier;
    }
  }
  return oldest;
}

bool loom_serve_text_prefix_cache_evict(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  loom_serve_text_prefix_entry_t* entry =
      loom_serve_text_prefix_cache_oldest(cache, protected_entry);
  if (!entry) {
    return false;
  }
  loom_serve_text_prefix_cache_release(cache, entry);
  return true;
}

iree_status_t loom_serve_text_prefix_cache_submit(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    loom_serve_text_row_t* row, iree_host_size_t count, const int32_t* tokens,
    const loom_serve_text_media_span_t* media_spans,
    iree_host_size_t media_span_count, iree_host_size_t extension_start,
    loom_serve_text_prefix_capture_kind_t capture_kind,
    const loom_serve_text_prefix_entry_t* protected_entry, bool* out_evicted,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_evicted = false;
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  // Include equality when checking ancestors; admission itself is strict.
  loom_serve_text_prefix_entry_t* ancestor = loom_serve_text_prefix_cache_find(
      cache, chat, count + 1, tokens, media_spans, media_span_count);
  loom_serve_text_prefix_entry_t* entry = NULL;
  if (capture_kind == LOOM_SERVE_TEXT_PREFIX_CAPTURE_TAIL) {
    if (ancestor && ancestor->count == count) {
      return iree_ok_status();
    }
    // The previous turn's prompt-end frontier is covered by this one; reusing
    // its record keeps one growing conversation from filling the table.
    if (ancestor && ancestor->tail &&
        loom_serve_text_prefix_cache_eligible(ancestor, protected_entry)) {
      entry = ancestor;
    }
  } else if (capture_kind == LOOM_SERVE_TEXT_PREFIX_CAPTURE_SHARED) {
    if (ancestor && ancestor->count == count) {
      return iree_ok_status();
    }
    // A shared boundary supersedes any intermediate chunk-boundary ancestor of
    // the same prefix; reclaiming its record in place avoids wasting a slot.
    if (ancestor && !ancestor->tail && !ancestor->shared &&
        loom_serve_text_prefix_cache_eligible(ancestor, protected_entry)) {
      entry = ancestor;
    }
  } else if (ancestor &&
             (cache->count == cache->capacity || count < extension_start ||
              ancestor->count >= extension_start)) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < cache->capacity && !entry; ++i) {
    if (!cache->entries[i].state) {
      entry = &cache->entries[i];
    }
  }
  if (!entry) {
    entry = loom_serve_text_prefix_cache_oldest(cache, protected_entry);
  }
  if (!entry) {
    return iree_ok_status();
  }
  int32_t* copy = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_clone(
      cache->host_allocator,
      iree_make_const_byte_span(tokens, count * sizeof(*tokens)),
      (void**)&copy));
  loom_serve_text_prefix_media_span_t* prefix_media_spans = NULL;
  iree_host_size_t prefix_media_span_count = 0;
  iree_status_t status = loom_serve_text_prefix_cache_media_copy(
      chat, count, media_spans, media_span_count, cache->host_allocator,
      &prefix_media_spans, &prefix_media_span_count);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(cache->host_allocator, copy);
    return status;
  }
  if (entry->state) {
    loom_serve_text_prefix_cache_release(cache, entry);
    *out_evicted = true;
  }
  status = loom_serve_text_row_submit_pin(row, &entry->state, out_frontier);
  if (iree_status_is_ok(status) && entry->state) {
    entry->tokens = copy;
    entry->count = count;
    entry->media_spans = prefix_media_spans;
    entry->media_span_count = prefix_media_span_count;
    entry->tail = (capture_kind == LOOM_SERVE_TEXT_PREFIX_CAPTURE_TAIL);
    entry->shared = (capture_kind == LOOM_SERVE_TEXT_PREFIX_CAPTURE_SHARED);
    loom_serve_text_prefix_cache_touch(cache, entry);
    ++cache->count;
  } else {
    iree_allocator_free(cache->host_allocator, copy);
    iree_allocator_free(cache->host_allocator, prefix_media_spans);
  }
  return status;
}
