#include <gtest/gtest.h>

#include "source_lcao/module_finite_field/finite_field_lcao.h"

TEST(FiniteFieldLCAODirectionRole, IgnoresTransverseDirection)
{
    const hamilt::FiniteFieldLCAODirectionRole role
        = hamilt::finite_field_lcao_direction_role(0.0);

    EXPECT_FALSE(role.couple_field);
}

TEST(FiniteFieldLCAODirectionRole, CouplesFieldAlongProjection)
{
    const hamilt::FiniteFieldLCAODirectionRole negative
        = hamilt::finite_field_lcao_direction_role(-0.25);
    EXPECT_TRUE(negative.couple_field);

    const hamilt::FiniteFieldLCAODirectionRole positive
        = hamilt::finite_field_lcao_direction_role(0.25);
    EXPECT_TRUE(positive.couple_field);
}
