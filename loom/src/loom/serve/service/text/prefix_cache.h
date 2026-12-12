// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_
#define LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_

#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/model.h"

#ifdef __cplusplus
extern "C" {
#endif

// One checked image projection intersecting a prefix checkpoint [0, count).
// Scoping media identity to consumed tokens lets requests share any common
// prefix before divergent or newly added images while preventing aliasing.
typedef struct loom_serve_text_prefix_media_span_t {
  // First logical input position replaced by this projection.
  uint32_t input_offset;
  // Projected rows within [0, entry->count), clamped at entry->count.
  uint32_t consumed_count;
  // Immutable content, geometry, placement, and preprocessing digest.
  loom_serve_media_digest_t identity_digest;
} loom_serve_text_prefix_media_span_t;

// An exact consumed-token and consumed-media frontier, independent of
// canonical chat histories. The service owner protects a selected record
// through reservation readiness.
typedef struct loom_serve_text_prefix_entry_t {
  // Owned immutable endpoint; NULL denotes an available record.
  loom_serve_text_checkpoint_t* state;
  // Owned token IDs that produced state, with no selected/unconsumed token.
  int32_t* tokens;
  // Consumed positions and number of IDs in tokens.
  iree_host_size_t count;
  // Owned ordered media spans intersecting [0, count), or NULL when none.
  loom_serve_text_prefix_media_span_t* media_spans;
  // Number of consumed media spans in media_spans.
  iree_host_size_t media_span_count;
  // Monotonic last successful admission or capture, for cold LRU eviction.
  uint64_t serial;
  // Prepared requests borrowing this immutable record across media work.
  iree_host_size_t pending;
  // Captured at a prompt-end pause rather than a chunk boundary. A later
  // prompt-end capture extending this history may take over its record.
  bool tail;
  // Captured at a shared boundary (e.g. system prompt). Eviction prefers
  // reclaiming chunk entries first, then tail entries, before shared entries.
  bool shared;
} loom_serve_text_prefix_entry_t;

typedef struct loom_serve_text_prefix_cache_t {
  // Allocator owning records and their compact token copies.
  iree_allocator_t host_allocator;
  // Fixed records mutated only by the serialized service owner.
  loom_serve_text_prefix_entry_t* entries;
  // Configured endpoint bound; zero disables lookup and capture.
  iree_host_size_t capacity;
  // Occupied records, including captures awaiting device readiness.
  iree_host_size_t count;
  // Monotonic recency identity, independent of session/request identity.
  uint64_t serial;
} loom_serve_text_prefix_cache_t;

// Allocates host records only. Native checkpoint capacity is reserved by the
// model configuration. Partial initialization supports reset/deinitialize.
iree_status_t loom_serve_text_prefix_cache_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_prefix_cache_t* out_cache);

// Releases normal completed owners. Failed readiness leaves native handles to
// model destruction; host copies can retire after CPU borrowers relinquish.
void loom_serve_text_prefix_cache_reset(loom_serve_text_prefix_cache_t* cache,
                                        iree_status_code_t terminal_code);
void loom_serve_text_prefix_cache_deinitialize(
    loom_serve_text_prefix_cache_t* cache);

// Finds the longest exact strict token prefix whose consumed media spans match
// the request in [0, entry->count). At least one known input remains so
// selection runs normally; this never synthesizes a selected pending token.
// Lookup is cold admission work and does not change recency on failed retries.
loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens,
    const loom_serve_text_media_span_t* media_spans,
    iree_host_size_t media_span_count);

// Records one successful admission using an endpoint, not a lookup attempt.
void loom_serve_text_prefix_cache_touch(loom_serve_text_prefix_cache_t* cache,
                                        loom_serve_text_prefix_entry_t* entry);

// Captures a natural intermediate prefill frontier. A matching ancestor may
// extend into an empty record once count reaches extension_start, unless that
// ancestor already reaches it. The caller derives extension_start from the
// prompt length and maximum scheduled prefill window. Descendants never evict
// an entry; new branches use ordinary LRU. The whole-request media key prevents
// a partial frontier from aliasing differently placed media. The row has
// completed accepted work; its active completion reservation survives capture.
// A new branch in a full table evicts its oldest unprotected entry. Capacity
// denial is ordinary: a zero frontier means no submitted pin. Any frontier must
// retire before lookup, eviction or further model mutation. Failure leaves
// accepted native ownership with the outer model.
//
typedef enum loom_serve_text_prefix_capture_kind_e {
  // Natural chunk-boundary frontier obeying extension_start.
  LOOM_SERVE_TEXT_PREFIX_CAPTURE_CHUNK = 0,
  // Shared prompt boundary (e.g. system prompt) kept independent of per-turn
  // tail replacement so new conversations reuse it on turn 1.
  LOOM_SERVE_TEXT_PREFIX_CAPTURE_SHARED = 1,
  // Prompt-end frontier expected to be extended by the same conversation's
  // next turn; may replace an unborrowed tail ancestor in place.
  LOOM_SERVE_TEXT_PREFIX_CAPTURE_TAIL = 2,
} loom_serve_text_prefix_capture_kind_t;

// A tail capture records a prompt-end frontier that a client's next turn is
// expected to extend. It ignores the chunk-boundary extension window: unless
// an equal frontier is retained, it replaces an unborrowed tail ancestor of the
// same history, else a free record, else the oldest unprotected entry.
// A shared capture ignores extension_start and allocates its own non-tail
// record so subsequent conversation tails do not overwrite it.
iree_status_t loom_serve_text_prefix_cache_submit(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    loom_serve_text_row_t* row, iree_host_size_t count, const int32_t* tokens,
    const loom_serve_text_media_span_t* media_spans,
    iree_host_size_t media_span_count, iree_host_size_t extension_start,
    loom_serve_text_prefix_capture_kind_t capture_kind,
    const loom_serve_text_prefix_entry_t* protected_entry, bool* out_evicted,
    loom_runtime_execution_frontier_t* out_frontier);

// Releases one unborrowed endpoint at a successfully retired model boundary.
// The caller schedules physical trim after logical release.
void loom_serve_text_prefix_cache_release(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry);
bool loom_serve_text_prefix_cache_evict(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry);

// Marks each reference eviction could release for one source retention query.
// The caller clears all model marks after that query, including on failure.
void loom_serve_text_prefix_cache_select_reclaimable(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_
