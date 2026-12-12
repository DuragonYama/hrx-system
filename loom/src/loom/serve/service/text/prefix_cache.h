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
  // Nonzero identity of this slot's current endpoint lifetime.
  uint64_t incarnation;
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
  // Last nonzero cache event identity, shared by incarnation and LRU recency.
  uint64_t serial;
} loom_serve_text_prefix_cache_t;

// Unowned endpoint identity retained by an active request. Cache records have
// stable addresses, while incarnation prevents slot reuse from forming an ABA
// match. The recency serial distinguishes an unchanged request-associated
// frontier from one subsequently admitted by another request.
typedef struct loom_serve_text_prefix_reference_t {
  // Stable cache slot, or NULL when the request has no such endpoint.
  const loom_serve_text_prefix_entry_t* entry;
  // Slot incarnation observed when the reference was formed.
  uint64_t incarnation;
  // Admission/capture recency observed when the reference was formed.
  uint64_t serial;
} loom_serve_text_prefix_reference_t;

// Prefix-cache provenance for one active request. These references own no
// checkpoint and do not protect entries from ordinary eviction.
typedef struct loom_serve_text_prefix_request_t {
  // Exact endpoint restored when this request was admitted, if any.
  loom_serve_text_prefix_reference_t restored;
  // Most recent endpoint captured by this request, if still recognizable.
  loom_serve_text_prefix_reference_t created;
} loom_serve_text_prefix_request_t;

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

// Captures unowned provenance after the selected entry's admission touch. The
// fixed cache records outlive active requests; release and reuse are detected
// by incarnation rather than prevented by a request-lifetime pin.
void loom_serve_text_prefix_request_initialize(
    const loom_serve_text_prefix_entry_t* restored_entry,
    loom_serve_text_prefix_request_t* out_request);

// Captures a natural intermediate prefill frontier after count reaches the
// stable semantic capture_start. A matching ancestor may extend once count
// reaches extension_start, unless that ancestor already reaches it. Both
// thresholds are independent of the physical epoch that happened to retire.
//
// A full table may advance the exact unchanged frontier created or restored by
// this request; a restored descendant also requires an earlier matching
// checkpoint to remain. A sole restored root is preserved while its late
// branch may replace the oldest unrelated endpoint. Protected, subsequently
// shared, evicted, and reincarnated entries are never replaced based on token
// count alone. Media spans are scoped to consumed tokens. The row has
// completed accepted work; its active completion reservation survives capture.
// Capacity denial is ordinary: a zero frontier means no submitted pin. Any
// frontier must retire before lookup, eviction or further model mutation.
// Failure leaves accepted native ownership with the outer model.
typedef enum loom_serve_text_prefix_capture_kind_e {
  // Natural chunk-boundary frontier obeying capture_start and extension_start.
  LOOM_SERVE_TEXT_PREFIX_CAPTURE_CHUNK = 0,
  // Shared prompt boundary (e.g. system prompt) kept independent of per-turn
  // tail replacement so new conversations reuse it on turn 1.
  LOOM_SERVE_TEXT_PREFIX_CAPTURE_SHARED = 1,
  // Prompt-end frontier expected to be extended by the same conversation's
  // next turn; may replace an unborrowed tail ancestor in place.
  LOOM_SERVE_TEXT_PREFIX_CAPTURE_TAIL = 2,
} loom_serve_text_prefix_capture_kind_t;
// A tail capture records a prompt-end frontier that a client's next turn is
// expected to extend. It ignores capture_start and extension_start: unless an
// equal frontier is retained, it replaces an unborrowed tail ancestor of the
// same history, else a free record, else the oldest unprotected entry.
// A shared capture ignores extension_start and allocates its own non-tail
// record so subsequent conversation tails do not overwrite it.
iree_status_t loom_serve_text_prefix_cache_submit(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    loom_serve_text_row_t* row, iree_host_size_t count, const int32_t* tokens,
    const loom_serve_text_media_span_t* media_spans,
    iree_host_size_t media_span_count, iree_host_size_t capture_start,
    iree_host_size_t extension_start,
    loom_serve_text_prefix_capture_kind_t capture_kind,
    loom_serve_text_prefix_request_t* request,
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
