#include <algorithm>
#include <llama2cpp/sampler.hpp>
#include <set>
#include <vector>

#include "gtest/gtest.h"

using namespace llama2cpp;

namespace {

// Samples `count` times from ten tokens that are all equally likely.
std::vector<int> sampleUniform(float32_t temperature, float32_t topp, unsigned long long seed, int count = 100) {
    Sampler sampler(10, temperature, topp, seed);
    std::vector<int> tokens;
    for (int i = 0; i < count; ++i) {
        Tensor<CPU, float32_t> logits(Shape(10));
        std::fill_n(logits.data(), logits.size(), 0.0f);
        tokens.push_back(sampler.sample(logits));
    }
    return tokens;
}

}  // namespace

// Seed 0, the default, means "seed from the clock". Used as it is, the generator would only return zeros,
// and always pick the first token.
TEST(Sampler, IsRandomWithoutASeed) {
    for (const float32_t topp : {0.9f, 1.0f}) {
        const auto tokens = sampleUniform(1.0f, topp, 0);
        EXPECT_GT(std::set<int>(tokens.begin(), tokens.end()).size(), 3u) << "topp = " << topp;
        EXPECT_NE(tokens, sampleUniform(1.0f, topp, 0)) << "topp = " << topp;
    }
}

TEST(Sampler, IsReproducibleWithASeed) {
    EXPECT_EQ(sampleUniform(1.0f, 0.9f, 42), sampleUniform(1.0f, 0.9f, 42));
    EXPECT_NE(sampleUniform(1.0f, 0.9f, 42), sampleUniform(1.0f, 0.9f, 43));
}

TEST(Sampler, PicksTheMostLikelyTokenAtTemperatureZero) {
    Sampler sampler(4, 0.0f, 0.9f, 0);
    Tensor<CPU, float32_t> logits(Shape(4));
    const std::vector<float32_t> values = {0.1f, 0.3f, 2.0f, -1.0f};
    std::copy(values.begin(), values.end(), logits.data());
    EXPECT_EQ(sampler.sample(logits), 2);
}
