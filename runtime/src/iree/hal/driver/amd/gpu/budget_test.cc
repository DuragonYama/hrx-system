// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdlib>
#include <string>

#include "iree/hal/driver/amd/gpu/device.h"
#include "iree/testing/gtest.h"

namespace {

void SetEnv(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value != nullptr ? value : "");
#else
  if (value != nullptr) {
    setenv(name, value, 1);
  } else {
    unsetenv(name);
  }
#endif
}

class BudgetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* previous = getenv("HRX_CODE_PUBLICATION_TIMEOUT_MS");
    had_previous_ = previous != nullptr;
    if (had_previous_) previous_ = previous;
    SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", nullptr);
  }
  void TearDown() override {
    if (had_previous_) {
      SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", previous_.c_str());
    } else {
      SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", nullptr);
    }
  }
  static uint32_t budget() {
    iree_hal_amd_gpu_device_options_t options;
    iree_hal_amd_gpu_device_options_initialize(&options);
    return options.code_publication_timeout_ms;
  }
  bool had_previous_ = false;
  std::string previous_;
};

TEST_F(BudgetTest, DefaultIsTenMinutes) {
  EXPECT_EQ(600000u, budget());
}

TEST_F(BudgetTest, EnvironmentOverridesTheDefault) {
  SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", "120000");
  EXPECT_EQ(120000u, budget());
}

TEST_F(BudgetTest, ZeroOrUnparsableValueIsIgnored) {
  SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", "0");
  EXPECT_EQ(600000u, budget());
  SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", "   ");
  EXPECT_EQ(600000u, budget());
  SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", "banana");
  EXPECT_EQ(600000u, budget());
  SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", "5ms");
  EXPECT_EQ(600000u, budget());
  SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", "-10");
  EXPECT_EQ(600000u, budget());
}

TEST_F(BudgetTest, AboveTheCapOrOverflowIsIgnored) {
  SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", "3600001");
  EXPECT_EQ(600000u, budget());
  SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", "4294967297");
  EXPECT_EQ(600000u, budget());
  SetEnv("HRX_CODE_PUBLICATION_TIMEOUT_MS", "3600000");
  EXPECT_EQ(3600000u, budget());
}

}  // namespace
