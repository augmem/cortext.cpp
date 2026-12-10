#include "../src/operations/standing_memory_internal.hpp"

#include <Eigen/Dense>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

namespace standing = cortext::operations::standing_memory_internal;

TEST_CASE ("Embedding-space standing directive detector handles edge cases safely",
           "[standing][unit]")
{
  Eigen::VectorXf empty;
  REQUIRE (standing::StandingDirectiveEmbeddingScore (empty)
           == Catch::Approx (-2.0));
  REQUIRE_FALSE (standing::IsStandingDirectiveEmbedding (empty));

  Eigen::VectorXf zero = Eigen::VectorXf::Zero (512);
  REQUIRE (standing::StandingDirectiveEmbeddingScore (zero)
           == Catch::Approx (-2.0));
  REQUIRE_FALSE (standing::IsStandingDirectiveEmbedding (zero));
}

TEST_CASE ("Embedding-space standing directive thresholds are finite across MRL dims",
           "[standing][unit]")
{
  for (const int dim : { 128, 256, 512, 768 })
    {
      const double thresh = standing::StandingDirectiveEmbeddingThreshold (dim);
      REQUIRE (std::isfinite (thresh));
      REQUIRE (thresh > 0.0);
      REQUIRE (thresh < 1.0);

      Eigen::VectorXf basis = Eigen::VectorXf::Zero (dim);
      basis[0] = 1.0f;
      const double s = standing::StandingDirectiveEmbeddingScore (basis);
      REQUIRE (std::isfinite (s));
      REQUIRE (s >= -2.0);
      REQUIRE (s <= 2.0);
      REQUIRE (standing::IsStandingDirectiveEmbedding (basis) == (s >= thresh));
    }
}
