// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;
using loom_serve::testing::text::StalledClient;

class PrefixServiceTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 2;
    return options;
  }

  void ExpectResponse(const std::string& response, const std::string& prompt,
                      size_t limit, size_t cached) {
    EXPECT_EQ(Content(response), Oracle::Complete(prompt, limit));
    EXPECT_NE(
        response.find("\"cached_tokens\":" + std::to_string(cached) + "}"),
        std::string::npos)
        << response;
    EXPECT_NE(response.find(
                  "\"prompt_tokens\":" + std::to_string(prompt.size()) + ","),
              std::string::npos)
        << response;
  }

  // An agent client replays its history without the reply's exact generated
  // text (for example, it drops reasoning), so the resident row cannot
  // continue and each turn replays. Returns the cached counts of three turns.
  std::vector<size_t> ReplayedAgentTurns() {
    std::vector<size_t> cached;
    std::string messages = Message("user", "abxabbxaxabb");
    std::string rendered = "abxabbxaxabb";
    for (const char* next : {"b", "a", "x"}) {
      const auto response = Read(Send(Request(messages, 2)));
      EXPECT_EQ(Content(response), Oracle::Complete(rendered, 2));
      const size_t begin = response.find("\"cached_tokens\":");
      EXPECT_NE(begin, std::string::npos) << response;
      cached.push_back(begin == std::string::npos
                           ? SIZE_MAX
                           : std::stoul(response.substr(begin + 16)));
      // Any reply text other than the generated one forces a replay.
      const std::string reply = Content(response) == "xx" ? "aa" : "xx";
      messages += "," + Message("assistant", reply) + "," +
                  Message("user", next);
      rendered += reply + "#" + next;
    }
    return cached;
  }
};

class RegisteredPrefixServiceTest : public PrefixServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }
};

class SinglePrefixServiceTest : public PrefixServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = PrefixServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 1;
    return options;
  }
};

class PrefixCaptureRetirementTest
    : public PrefixServiceTest,
      public ::testing::WithParamInterface<iree_host_size_t> {};

TEST_F(PrefixServiceTest, SharesActiveSourceWithIndependentDivergentRequests) {
  Start(4);
  StalledClient source;
  ASSERT_NO_FATAL_FAILURE(
      source.Send(server_, Request(Message("user", "abxabbxa"), 25)));
  const std::string held =
      R"("phase":"idle","queued_requests":0,"active_requests":1)";
  WaitModelState("fixture-text", held);

  // A real carrier-held source remains active with an outstanding completion
  // reservation. The cached first page is already usable by unrelated peers.
  for (const auto& [prompt, cached] :
       std::vector<std::pair<std::string, size_t>>{
           {"abxaxbb", 4}, {"abxa", 0}, {"abxax", 4}, {"axb", 0}}) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 3))), prompt, 3,
                   cached);
    WaitModelState("fixture-text", held);
  }

  // Cancelling the original row does not cancel an independently retained
  // immutable endpoint or change the tokens selected from another branch.
  ASSERT_NO_FATAL_FAILURE(source.Close());
  WaitModelState("fixture-text",
                 R"("phase":"idle","queued_requests":0,"active_requests":0)");
  ExpectResponse(Read(Send(Request(Message("user", "abxabx"), 3))), "abxabx", 3,
                 4);
  const auto log =
      Read(Send("", "X-Loom-Model: fixture-text\r\n", "/logz", "GET"));
  EXPECT_NE(log.find(R"("event":"prefix_capture")"), std::string::npos) << log;
}

TEST_F(PrefixServiceTest, PreservesNamedCompletedHistoryAfterAutomaticReuse) {
  Start(4);
  ExpectResponse(Read(Send(Request(Message("user", "abxabb"), 2))), "abxabb", 2,
                 0);
  const std::string prompt = "abxaxa";
  const auto first = Read(
      Send(Request(Message("user", prompt), 3), "X-Loom-Session: branch\r\n"));
  ExpectResponse(first, prompt, 3, 4);
  const std::string output = Content(first);
  const auto next = Read(Send(
      Request(Message("user", prompt) + "," + Message("assistant", output) +
                  "," + Message("user", "b"),
              3),
      "X-Loom-Session: branch\r\n"));
  ExpectResponse(next, prompt + output + "#b", 3, prompt.size() + 2);
}

TEST_F(PrefixServiceTest, LruEvictionKeepsRecentlyUsedAncestor) {
  Start(4);
  auto run = [&](const std::string& prompt, size_t cached) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  };
  run("abxabb", 0);
  run("baxaxx", 0);
  run("abxaxx", 4);
  run("xabaax", 0);
  run("abxaab", 4);
  run("baxaxb", 0);
}

TEST_F(PrefixServiceTest, SpareEndpointRetainsSharedAndLateFrontiers) {
  Start(4);
  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 0);
  // The natural four-token frontier serves an earlier divergent request,
  // while the twelve-token frontier skips replay on the longer branch.
  const std::string short_branch = "abxaxbb";
  ExpectResponse(Read(Send(Request(Message("user", short_branch), 2))),
                 short_branch, 2, 4);
  const std::string long_branch = "abxabbxaxabbxx";
  ExpectResponse(Read(Send(Request(Message("user", long_branch), 2))),
                 long_branch, 2, 12);
}

TEST_F(PrefixServiceTest,
       FullCacheAdvancesLateFrontierWithoutDroppingEarlierBranch) {
  Start(4);
  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 0);

  // The first request fills both records with four- and twelve-token
  // checkpoints. A later continuation advances the twelve-token checkpoint
  // while the four-token checkpoint remains available to an earlier fork.
  const std::string extended = initial + "bbxabbax";
  ExpectResponse(Read(Send(Request(Message("user", extended), 2))), extended, 2,
                 12);
  const std::string early_branch = "abxaxbb";
  ExpectResponse(Read(Send(Request(Message("user", early_branch), 2))),
                 early_branch, 2, 4);
  const std::string retry = extended.substr(0, 20) + "bxa";
  ExpectResponse(Read(Send(Request(Message("user", retry), 2))), retry, 2, 20);
}

TEST_F(PrefixServiceTest, FullCacheFollowsBranchFromRestoredSharedRoot) {
  Start(4);
  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 0);

  // Each sibling restores the shared four-token root. Its late frontier
  // replaces the prior leaf, while the root remains available to the next
  // branch. Consecutive branches diverge immediately after the root.
  for (size_t ordinal = 0; ordinal < 12; ++ordinal) {
    std::string sibling = "abxa";
    sibling.push_back("xba"[ordinal % 3]);
    size_t value = ordinal;
    for (size_t position = 0; position < 9; ++position) {
      sibling.push_back("abx"[value % 3]);
      value /= 3;
    }
    ExpectResponse(Read(Send(Request(Message("user", sibling), 2))), sibling, 2,
                   4);
    ExpectResponse(Read(Send(Request(Message("user", sibling), 2))), sibling, 2,
                   12);
  }
  const std::string short_branch = "abxaxbb";
  ExpectResponse(Read(Send(Request(Message("user", short_branch), 2))),
                 short_branch, 2, 4);
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 4);
}

TEST_F(PrefixServiceTest, DescendantsDoNotEvictCoveredBranches) {
  Start(4);
  // Each cold request advances the frontier it created without evicting the
  // other branch's late endpoint.
  const std::pair<std::string, size_t> cases[] = {
      {"abxabbxaxabbax", 0},
      {"baxaxabbxabbax", 0},
      {"abxabbxaxabbxx", 12},
      {"baxaxabbxabbxx", 12},
  };
  for (const auto& [prompt, cached] : cases) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  }
}

TEST_F(SinglePrefixServiceTest, AdvancesUnsharedFrontierWithoutSpareCapacity) {
  Start(4);
  // The cold request owns the only endpoint until it is reused, so its useful
  // late frontier can replace its earlier capture. An earlier divergence no
  // longer matches once that unshared frontier advances.
  const std::pair<std::string, size_t> cases[] = {
      {"abxabbxaxabbax", 0},
      {"abxabbxaxabbxx", 12},
      {"abxaxbb", 0},
  };
  for (const auto& [prompt, cached] : cases) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  }
}

TEST_F(PrefixServiceTest, PressureReplaysWhenSelectedPrefixCannotFit) {
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto options = ModelOptions();
  options.pool_capacity = 16;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  // A partial two-page endpoint consumes six tokens. Restoring a full-pool
  // request would need its shared partial tail plus a private replacement.
  // Dropping the optional prefix makes all sixteen positions available.
  Start(3);
  ExpectResponse(Read(Send(Request(Message("user", "abxabxabb"), 1))),
                 "abxabxabb", 1, 0);
  ExpectResponse(Read(Send(Request(Message("user", "abxabxabab"), 7))),
                 "abxabxabab", 7, 0);
}

TEST_F(RegisteredPrefixServiceTest,
       DynamicDeclarationReservesIndependentEndpointQuotas) {
  StartManaged();
  std::string declaration =
      Declaration("fixture-text", directory_, "open",
                  R"(,"prefix_cache_capacity":2,"session_cache_capacity":2)");
  ASSERT_EQ(
      Read(Send(declaration, "", "/v1/models/register")).find("HTTP/1.1 202"),
      0u);
  const std::string prefix(32, 'a');
  ExpectResponse(Read(Send(Request(Message("user", prefix + "bb"), 2),
                           "X-Loom-Session: first\r\n")),
                 prefix + "bb", 2, 0);
  ExpectResponse(Read(Send(Request(Message("user", prefix + "xx"), 2),
                           "X-Loom-Session: second\r\n")),
                 prefix + "xx", 2, 32);
  for (const auto& name : {"first", "second"}) {
    const auto pinned =
        Read(Send("", "X-Loom-Session: " + std::string(name) + "\r\n",
                  "/v1/checkpoints/" + std::string(name)));
    EXPECT_EQ(pinned.find("HTTP/1.1 201"), 0u) << pinned;
  }
}

TEST_P(PrefixCaptureRetirementTest,
       StopRetiresAcceptedCaptureBeforeReleasingOwners) {
  auto options = ServiceOptions();
  options.chunk_size = 4;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);
  const int client = Send(Request(Message("user", "abxabbxaxa"), 12));
  loom_serve_http_claim_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface, &connection));
  const auto capture_accepted = [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
               "prefix_capture" &&
           interface.telemetry.counters->input_tokens == GetParam();
  };
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, capture_accepted));
  EXPECT_TRUE(interface.runtime.vtable->is_pending(interface.runtime.self));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      interface,
      [&] {
        return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
               !interface.runtime.vtable->is_active(interface.runtime.self);
      },
      LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(interface.telemetry.counters->input_tokens, GetParam());
  EXPECT_EQ(interface.telemetry.counters->output_tokens, 0u);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
  Read(client, /*allow_empty=*/true);
  for (iree_host_size_t i = 0; i < options.row_count; ++i) {
    loom_serve_text_row_reset_retired(loom_serve_text_model_row(model_, i));
  }
  const auto pool = loom_serve_text_model_pool_usage(model_);
  EXPECT_EQ(pool.available, pool.capacity);
}

INSTANTIATE_TEST_SUITE_P(NaturalFrontiers, PrefixCaptureRetirementTest,
                         ::testing::Values(4, 8));

// Sets the prompt-end pause settings read when a service is created.
class ScopedPrefixPause {
 public:
  ScopedPrefixPause(const char* tail, const char* minimum) {
    setenv("LOOM_SERVE_PREFIX_TAIL", tail, 1);
    setenv("LOOM_SERVE_PREFIX_TAIL_MIN", minimum, 1);
  }
  ~ScopedPrefixPause() {
    unsetenv("LOOM_SERVE_PREFIX_TAIL");
    unsetenv("LOOM_SERVE_PREFIX_TAIL_MIN");
  }
};

TEST_F(PrefixServiceTest, ReplayedTurnsResumeAtPromptEndPause) {
  ScopedPrefixPause pause("2", "1");
  Start(4);
  // The first prompt (12 tokens) pauses at 10. Each later turn appends four
  // tokens, resumes at the previous pause, and pauses two before its own end.
  EXPECT_EQ(ReplayedAgentTurns(), (std::vector<size_t>{0, 10, 14}));
  const auto log =
      Read(Send("", "X-Loom-Model: fixture-text\r\n", "/logz", "GET"));
  EXPECT_NE(log.find(R"("event":"prefix_capture")"), std::string::npos) << log;
}

TEST_F(PrefixServiceTest, ReplayedTurnsUseChunkFrontiersWithoutPause) {
  ScopedPrefixPause pause("0", "1");
  Start(4);
  // Without the pause only chunk frontiers are retained, and a full table of
  // ancestors stops following the conversation.
  const auto cached = ReplayedAgentTurns();
  ASSERT_EQ(cached.size(), 3u);
  EXPECT_EQ(cached[0], 0u);
  EXPECT_LT(cached[1], 10u);
  EXPECT_LT(cached[2], 14u);
}

TEST_F(PrefixServiceTest, ShortPromptsDoNotPause) {
  ScopedPrefixPause pause("2", "64");
  Start(4);
  // The minimum gain disables the pause, preserving the chunk frontiers.
  EXPECT_EQ(ReplayedAgentTurns()[1], 8u);
}

class ScopedSystemPrefixPause {
 public:
  ScopedSystemPrefixPause(const char* tail, const char* minimum,
                          const char* sys_enabled, const char* sys_min) {
    setenv("LOOM_SERVE_PREFIX_TAIL", tail, 1);
    setenv("LOOM_SERVE_PREFIX_TAIL_MIN", minimum, 1);
    setenv("LOOM_SERVE_PREFIX_SYSTEM", sys_enabled, 1);
    setenv("LOOM_SERVE_PREFIX_SYSTEM_MIN", sys_min, 1);
  }
  ~ScopedSystemPrefixPause() {
    unsetenv("LOOM_SERVE_PREFIX_TAIL");
    unsetenv("LOOM_SERVE_PREFIX_TAIL_MIN");
    unsetenv("LOOM_SERVE_PREFIX_SYSTEM");
    unsetenv("LOOM_SERVE_PREFIX_SYSTEM_MIN");
  }
};

class LargePrefixServiceTest : public PrefixServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = PrefixServiceTest::ModelOptions();
    options.checkpoint_capacity = 0;
    options.cache.prefix_capacity = 6;
    return options;
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = PrefixServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 6;
    return options;
  }
};

TEST_F(LargePrefixServiceTest, SystemPromptBoundarySharedAcrossFreshChats) {
  ScopedSystemPrefixPause pause("2", "1", "1", "4");
  Start(8);
  // System prompt is 10 tokens (NOT a multiple of chunk size 8!).
  const std::string sys = "abxabbxaxa";
  const std::string user1 = "bbxaab";
  const std::string user2 = "xabbba";

  // Conversation 1 runs cold, captures shared system boundary at 10 and tail
  // at 14.
  const auto r1 = Read(Send(
      Request(Message("system", sys) + "," + Message("user", user1), 2)));
  ExpectResponse(r1, sys + user1, 2, 0);

  // Conversation 2 has a completely different user message after the exact
  // same 10-token system prompt: hits 10/16 on Turn 1 instead of chunk 8!
  const auto r2 = Read(Send(
      Request(Message("system", sys) + "," + Message("user", user2), 2)));
  ExpectResponse(r2, sys + user2, 2, 10);

  // Conversation 1 Turn 2 (forced replay) resumes at its 14-token tail and
  // replaces its tail in place WITHOUT evicting or overwriting the shared
  // 10-token system checkpoint.
  const std::string reply1 = Content(r1) == "xx" ? "aa" : "xx";
  const auto r1_t2 = Read(Send(Request(
      Message("system", sys) + "," + Message("user", user1) + "," +
          Message("assistant", reply1) + "," + Message("user", "ba"),
      2)));
  ExpectResponse(r1_t2, sys + user1 + reply1 + "#ba", 2, 14);

  // Conversation 3 still hits the shared 10-token system checkpoint on Turn 1!
  const std::string user3 = "aabxbb";
  const auto r3 = Read(Send(
      Request(Message("system", sys) + "," + Message("user", user3), 2)));
  ExpectResponse(r3, sys + user3, 2, 10);
}

TEST_F(LargePrefixServiceTest, SystemPromptBoundaryDisabledFallsBackToChunks) {
  ScopedSystemPrefixPause pause("2", "1", "0", "4");
  Start(8);
  const std::string sys = "abxabbxaxa";
  const auto r1 = Read(Send(
      Request(Message("system", sys) + "," + Message("user", "bbxaab"), 2)));
  ExpectResponse(r1, sys + "bbxaab", 2, 0);
  const auto r2 = Read(Send(
      Request(Message("system", sys) + "," + Message("user", "xabbba"), 2)));
  // Without system-boundary capture, falls back to chunk boundary 8.
  ExpectResponse(r2, sys + "xabbba", 2, 8);
}

TEST_F(PrefixServiceTest, SharedSystemPromptSurvivesTailChurnAndReplacesChunk) {
  // PrefixServiceTest has prefix_cache_capacity = 2.
  // With 2 slots total:
  // - Chat 1 captures chunk at 8, then SHARED at 10 (replaces chunk 8 in place,
  //   using 1 slot!), then TAIL at 14 (uses slot 2).
  // - Chat 2 shares system prompt (10), then captures TAIL at 14. Eviction
  //   must evict Chat 1's TAIL (tier 1) rather than SHARED (tier 2)!
  // - Chat 3 MUST still hit the SHARED 10-token system prompt!
  ScopedSystemPrefixPause pause("2", "1", "1", "4");
  Start(8);
  const std::string sys = "abxabbxaxa";
  const auto r1 = Read(Send(
      Request(Message("system", sys) + "," + Message("user", "bbxaab"), 2)));
  ExpectResponse(r1, sys + "bbxaab", 2, 0);

  const auto r2 = Read(Send(
      Request(Message("system", sys) + "," + Message("user", "xabbba"), 2)));
  ExpectResponse(r2, sys + "xabbba", 2, 10);

  const auto r3 = Read(Send(
      Request(Message("system", sys) + "," + Message("user", "aabxbb"), 2)));
  ExpectResponse(r3, sys + "aabxbb", 2, 10);

  // Even after another unrelated conversation without this system prompt
  // churns the tail slot, wait: an unrelated prompt touches slot 2 (TAIL)
  // before touching SHARED (tier 2)!
  const auto r_other =
      Read(Send(Request(Message("user", "baxaxabbxabb"), 2)));
  ExpectResponse(r_other, "baxaxabbxabb", 2, 0);

  // Shared system prompt STILL survived in slot 0 despite 2-slot capacity!
  const auto r4 = Read(Send(
      Request(Message("system", sys) + "," + Message("user", "bbabxa"), 2)));
  ExpectResponse(r4, sys + "bbabxa", 2, 10);
}

TEST_F(PrefixServiceTest,
       ContinuationEpochsExtendsLateChunkFrontierIntoFinalChunk) {
  ScopedPrefixPause pause("0", "1");
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto model_options = ModelOptions();
  model_options.prefill_capacity = 4;
  model_options.draft_depth = 3;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &model_options, host_allocator_, &model_));

  auto options = ServiceOptions();
  options.chunk_size = 4;
  options.continuation_epochs = 2;
  options.scheduling_quantum = 1;
  options.prefix_cache_capacity = 2;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);

  // 22-token prompt with chunk_size=4 and continuation_epochs=2 (window=8).
  // Under a tight scheduling quantum, turns retire on 4-token chunk boundaries.
  // The late chunk frontier must extend to 20 (leaving 2 < chunk_size tail
  // tokens) instead of stopping at 16 (leaving 6 > chunk_size tail tokens).
  const std::string prompt = "abxabbxaxabbxaxabbxaxa";
  const int first_client = Send(Request(Message("user", prompt), 2));
  loom_serve_http_claim_t* first_connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(first_client, interface, &first_connection));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto s = interface.snapshot(interface.runtime.self);
    return !s.active_requests && !s.queued_requests &&
           !interface.runtime.vtable->is_pending(interface.runtime.self);
  }));
  ExpectResponse(Read(first_client), prompt, 2, 0);

  const std::string replay = prompt.substr(0, 20) + "bb";
  const int second_client = Send(Request(Message("user", replay), 2));
  loom_serve_http_claim_t* second_connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(second_client, interface, &second_connection));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    const auto s = interface.snapshot(interface.runtime.self);
    return !s.active_requests && !s.queued_requests &&
           !interface.runtime.vtable->is_pending(interface.runtime.self);
  }));
  ExpectResponse(Read(second_client), replay, 2, 20);

  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
}

}  // namespace
