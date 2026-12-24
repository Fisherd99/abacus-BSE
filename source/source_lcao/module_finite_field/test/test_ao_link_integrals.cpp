#include <gtest/gtest.h>

#include "source_lcao/module_finite_field/ao_link_integrals.h"

namespace
{
using Complex = std::complex<double>;
using Vector = ModuleBase::Vector3<double>;

// Exercise the production atom-pair quadrature without building a neighbor list.
class PairQuadrature : public FiniteFieldFROverlap<Complex>
{
  public:
    void setup(const UnitCell& cell, const LCAO_Orbitals& orbitals, const Vector& q)
    {
        ucell = &cell;
        ptr_orb_ = &orbitals;
        momentum_transfer = q;
        fr = [q](Vector r) { return std::exp(Complex(0.0, -(q * r))); };
        radial_grid_num = 40;
        Leb_grid = new ModuleBase::Lebedev_laikov_grid(110);
        Leb_grid->generate_grid_points();
    }

    Complex evaluate(const Parallel_Orbitals& layout, Complex* bra, Complex* ket)
    {
        calculate_center_gradients = bra != nullptr;
        std::array<Complex*, 3> d_bra{};
        std::array<Complex*, 3> d_ket{};
        if (calculate_center_gradients)
        {
            for (int axis = 0; axis < 3; ++axis)
            {
                d_bra[axis] = &bra[axis];
                d_ket[axis] = &ket[axis];
            }
        }
        Complex value;
        const Vector displacement = ucell->get_tau(1) - ucell->get_tau(0);
        cal_FR_IJR(0, 1, &layout, displacement, &value, d_bra, d_ket);
        return value;
    }
};
}

TEST(FiniteFieldQuadrature, CenterGradientsMatchDisplacedLinks)
{
    // A p orbital exercises the angular derivative. Smooth decay at the
    // cutoff keeps displaced samples away from a hard orbital boundary.
    constexpr int nr = 121;
    constexpr double dr = 0.05;
    std::vector<double> radii(nr);
    std::vector<double> spacing(nr, dr);
    std::vector<double> psi(nr);
    for (int i = 0; i < nr; ++i)
    {
        const double r = i * dr;
        radii[i] = r;
        psi[i] = r * std::exp(-r * r);
    }
    LCAO_Orbitals orbitals;
    auto& orbital = orbitals.Phi[0];
    orbital.chi().resize(1);
    orbital.chi()[0].set_orbital_info("X", 0, 1, 0, nr, spacing.data(), radii.data(),
                                     Numerical_Orbital_Lm::Psi_Type::Psi, psi.data(),
                                     101, 0.1, dr, false, false, false);
    const int nchi[] = {0, 1};
    orbital.set_orbital_info(0, "X", 1, nchi, 1);

    Atom species;
    species.na = 2;
    species.nw = 1;
    species.nwl = 1;
    species.iw2l = {1};
    species.iw2m = {1};
    species.iw2n = {0};
    species.tau = {Vector(0.21, -0.32, 0.14), Vector(-0.41, 0.17, 0.53)};
    UnitCell cell;
    cell.lat0 = 1.0;
    cell.nat = 2;
    cell.ntype = 1;
    cell.atoms = &species;
    cell.iat2it = new int[2]{0, 0};
    cell.iat2ia = new int[2]{0, 1};
    cell.set_iat2iwt(1);
    Parallel_Orbitals layout;
    layout.set_serial(2, 2);
    layout.set_atomic_trace(cell.get_iat2iwt(), 2, 2);

    PairQuadrature pair;
    const Vector q(0.31, -0.27, 0.48);
    pair.setup(cell, orbitals, q);
    Complex gradient[2][3]{};
    pair.evaluate(layout, gradient[0], gradient[1]);
    constexpr double step = 1e-5;
    for (int atom = 0; atom < 2; ++atom)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            double& coordinate = species.tau[atom][axis];
            const double initial = coordinate;
            coordinate = initial + step;
            const Complex plus = pair.evaluate(layout, nullptr, nullptr);
            coordinate = initial - step;
            const Complex minus = pair.evaluate(layout, nullptr, nullptr);
            coordinate = initial;
            const Complex difference = (plus - minus) / (2 * step);
            EXPECT_GT(std::abs(difference), 1e-5);
            EXPECT_LT(std::abs(gradient[atom][axis] - difference), 1e-7)
                << "center " << atom << ", component " << axis
                << ", analytic " << gradient[atom][axis] << ", FD " << difference;
        }
    }
}
