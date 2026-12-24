# Finite-field BEC and electronic polarizability

This directory records the complete, environment-independent ABACUS workflow
for computing Born effective charges (BECs) and the clamped-ion electronic
polarizability tensor by finite differences.  It deliberately does not contain
scheduler commands, executable paths, pseudopotential paths, MPI settings, or
machine-specific configuration.

## What is computed

The workflow always runs a zero-field `zero` SCF first, then runs one or three
finite-field response SCFs per Cartesian direction:

```text
central:  zero + {x,y,z}_{minus,plus}          (7 SCFs)
forward:  zero + {x,y,z}_plus                  (4 SCFs)
backward: zero + {x,y,z}_minus                 (4 SCFs)
```

For field direction `beta` and Cartesian response component `alpha`, the tools
use the following convention:

```text
central:  polarizability[beta, alpha]
              = 4 pi sqrt(2) [P_alpha(+E_beta) - P_alpha(-E_beta)] / (2 E)
forward:  polarizability[beta, alpha]
              = 4 pi sqrt(2) [P_alpha(+E_beta) - P_alpha(0)] / E
backward: polarizability[beta, alpha]
              = 4 pi sqrt(2) [P_alpha(0) - P_alpha(-E_beta)] / E

BEC[atom, beta, alpha]
    = [F_atom,alpha(positive) - F_atom,alpha(negative)]
      / [factor * E * 13.605693122994 * 1.889725988579 * sqrt(2)]
```

The `factor` is `2` for `central` and `1` for one-sided schemes; the
`positive`/`negative` cases are `plus`/`minus`, `plus`/`zero`, or
`zero`/`minus`, respectively.  `finite_field_amp` is in the ABACUS
finite-field convention, polarization is read in `e/bohr^2`, force is read in
`eV/Angstrom`, polarizability is dimensionless, and BEC is in units of the
elementary charge.  Tensor rows are the applied-field direction; columns are
the measured polarization or force direction.  This convention matches a
row-major extxyz tensor such as `xx xy xz yx yy yz zx zy zz`.

The `sqrt(2)` factors are part of the current ABACUS finite-field amplitude
conversion.  Do not silently remove them when comparing with another code.

## Important force rule

BECs are obtained from force differences.  Therefore:

- `central`: all six nonzero-field cases **must** use `cal_force 1`;
- `forward`/`backward`: the three field cases and the `zero` case **must** use
  `cal_force 1` (`prepare_cases.py` rejects one-sided BEC with
  `--no-zero-force`).

If only polarizability is requested, field cases may use `cal_force 0`; this
faster layout cannot subsequently produce BECs.

## Stress support

The current homogeneous finite-field implementation provides the complete
stress only at zero field amplitude.  PW and LCAO reject `finite_field 1` with
`cal_stress 1` when `finite_field_amp` is nonzero, because neither includes
the derivative of the finite-field electric enthalpy with respect to strain.
The `zero` case therefore supports `cal_stress 1` (ordinary zero-field stress,
comparable with reference data), while all finite-field response cases always
use `cal_stress 0`.  Do not use these calculations for piezoelectric response,
electrostriction, variable-cell relaxation under field, or any other property
requiring a derivative of the electric enthalpy with respect to strain.

## Zero-first charge-density reuse

By default (`--reuse-zero-charge`), the zero-field SCF is the reference and its
converged charge density is reused as the initial guess for every field case:

1. `prepare_cases.py` sets `out_chg 0 3` in `zero` so that ABACUS writes
   `OUT.<zero_suffix>/<zero_suffix>-CHARGE-DENSITY.restart`.
2. Field cases are prepared with `init_chg file`, `read_file_dir auto`, and
   `out_chg -1` (no redundant restart writes).
3. After the `zero` SCF converges, run `stage_zero_charge.py` to copy the
   restart density into each field case's `OUT.<suffix>/` directory.
4. Run all field SCFs.

The staging script reads `workflow.json` and verifies that the zero-field
restart file exists before copying it; run the zero SCF first.  Use
`--no-reuse-zero-charge` to skip this coupling and let field cases start from
their own atomic initial density.

## LCAO AO-link reuse

For LCAO calculations, `prepare_cases.py` sets
`finite_field_lcao_link_dir` to a shared directory (`OUTPUT/ao-links` by
default, or `--link-dir PATH`).  ABACUS caches each direction's generalized
overlap AO links on disk in per-lattice-direction subdirectories (`direction_1`,
`direction_2`, `direction_3`), each containing `links.meta` (layout-independent
key) and `links.bin` (per-k global matrices).  Force center derivatives are not
cached; they are generated and contracted atom by atom during force evaluation.
The `zero` SCF and all field cases then reuse the same links instead of
rebuilding them; separate calculations with the same geometry, k mesh, basis,
overlap backend, and `rayleigh_lmax` can point at the same directory even when
they use different MPI rank counts, two-dimensional process grids, or matrix
block sizes (`nb2d`).  Cached matrices are stored in a layout-independent global
form and distributed with MPI-IO on read; entries are validated against
geometry, k points, orbital data, lattice direction, overlap backend,
`rayleigh_lmax`, and stored matrix dimensions.  Mismatches or missing files
fall back to recomputation.  The cache is independent of field amplitude and is
logged in `running_scf.log`.

## 1. Prepare a template

Create a directory containing a valid zero-field ABACUS setup:

```text
template/
  INPUT
  STRU
  KPT
```

The structure, pseudopotentials/orbitals, functional, basis, cutoff, k mesh,
smearing, number of bands, and SCF tolerances must remain identical in all
calculations.  Use an insulating structure and disable symmetry unless the
finite-field implementation explicitly supports the desired symmetry.

For LCAO, the recommended overlap backend is currently:

```text
finite_field_lcao_overlap rayleigh_expansion
finite_field_lcao_lmax    6
```

Converge the orbital basis, k mesh, cutoff, field magnitude, SCF threshold, and
Rayleigh `lmax` for the target system.  A good initial field magnitude is
`5e-4`, but it is not universal.  Repeat with half the field and verify that
the response is stable.

For a full LCAO tensor, use an ABACUS revision that reports all three Cartesian
components in the block beginning with
`Finite-field LCAO polarization_e_per_bohr2` (followed by `electronic=`,
`total=`, and `E_finite_field=` lines).  Older revisions reported only the
active direction and consequently produced zero transverse components.

## 2. Generate cases

Centered difference (default), both properties:

```bash
python3 prepare_cases.py template run --field 5e-4 \
  --scheme central --properties bec,polarizability
```

One-sided difference (forward `+E` or backward `-E`), polarizability only:

```bash
python3 prepare_cases.py template run --field 5e-4 \
  --scheme forward --properties polarizability
python3 prepare_cases.py template run --field 5e-4 \
  --scheme backward --properties polarizability
```

The command copies `INPUT`, `STRU`, and `KPT`, then changes only the suffix,
field direction/amplitude, force/stress switches, charge-restart settings, and
(for LCAO) the shared link-cache directory.  It writes `workflow.json` with the
scheme, field, properties, and case metadata.  Existing case directories are
refused unless `--overwrite` is supplied; `--overwrite` recreates all case
directories, including removal of stale `OUT.*` results.

## 3. Run the workflow

Run ABACUS in `run/zero` first.  Then stage its restart charge density and run
the field cases:

```bash
(cd run/zero && abacus)
python3 stage_zero_charge.py run
(cd run/x_plus && abacus)
# ... repeat for the remaining generated field cases ...
```

The execution mechanism is intentionally outside this workflow.  If you use
`--no-reuse-zero-charge`, skip `stage_zero_charge.py` and run the field cases
in any order.

## 4. Analyze completed calculations

```bash
python3 analyze_response.py run --output response.json
```

The analyzer reads `workflow.json` when present, otherwise infers the scheme
from the case directories; `--scheme central|forward|backward` overrides it.
The field magnitude is read from the generated `INPUT` files and checked for
consistency, and can be asserted explicitly:

```bash
python3 analyze_response.py run --field 5e-4 --output response.json
```

The analyzer requires all included SCFs to be converged.  For `central`, it
requires polarization output in the six nonzero-field logs; for one-sided
schemes, it requires polarization in `zero` and in the three field cases.  The
analyzer produces both properties by default and fails if any required force
table is absent.  For a deliberately polarization-only calculation, use:

```bash
python3 analyze_response.py run --polarizability-only --output response.json
```

It writes:

- `response.json`: scheme, inputs, convergence, timing, polarization tensor,
  BECs, acoustic sum, and diagnostic warnings;
- `response.bec.csv`: one row per atom, in ABACUS force-output order;
- `response.polarizability.csv`: the 3 x 3 tensor.

ABACUS prints atoms grouped by species in its force table.  If a downstream
dataset uses a different atom order, supply a JSON list mapping each ABACUS
grouped index to its desired zero-based index:

```bash
python3 analyze_response.py run --atom-map grouped_to_target.json
```

For example, `[2, 0, 1]` means grouped atom 0 is written as target atom 2.
The JSON report retains both grouped-order and mapped-order tensors.

## Validation checklist

Before accepting a result, verify all of the following:

1. All included logs contain `#SCF IS CONVERGED#` and no non-convergence marker.
2. Field inputs match the requested stencil: exact `+E/-E` pairs for `central`,
   or consistent `+E` (`forward`) / `-E` (`backward`) magnitudes.
3. BEC runs contain one force row per atom in every required force output
   (`zero` included for one-sided schemes).
4. No nonzero-field result is interpreted as a finite-field stress; stress is
   taken only from the `zero` calculation.
5. `max_abs_acoustic_sum_e` is small; a large value signals numerical or
   parsing problems, or an unconverged response.
6. For a nonmagnetic insulating equilibrium structure, compare
   `max_abs_polarizability_antisymmetric` with the desired tolerance.
7. Inspect warnings about polarization branch jumps.
8. Repeat at half field.  A stable derivative rules out finite-field
   nonlinearity but does not establish basis-set convergence.
9. Compare LCAO against the same finite-field algorithm in a converged PW basis
   before attributing differences to the overlap backend.

Do not mix this periodic Berry-phase workflow (`finite_field`) with the slab
sawtooth electric potential (`efield`).
