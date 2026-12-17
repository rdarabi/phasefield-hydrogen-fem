# phasefield-hydrogen-fe

Staggered finite-element phase-field solver for hydrogen-assisted fracture. It is the reference
solver used to verify the graph-neural-network (GNN) solver in

> R. Darabi, N. Haghdadi, *A graph neural network phase-field framework for thermo-chemo-mechanical
> hydrogen-assisted fracture*, Theoretical and Applied Fracture Mechanics (submitted).

The solver is a single Python file (`fe_pf_hydrogen.py`), needs only NumPy and SciPy, and runs on
one CPU core.

## Model

| Ingredient | Implementation |
|---|---|
| Kinematics | plane strain, small strains |
| Phase field | AT1, volumetric–deviatoric energy split |
| Discretisation | linear triangles, one-point quadrature (element-mean damage) |
| Irreversibility | bound constraint d ≥ d<sub>n</sub> (previous load step) |
| Pre-crack | d = 1 on the nodes of the elements crossed by the crack line |
| Displacement problem | Newton's method, sparse direct solver |
| Phase-field problem | bound-constrained QP, primal–dual active-set method |
| Coupling | alternate minimisation, over-relaxation factor 1.8 after 20 iterations |
| Hydrogen transport | stress-assisted diffusion, backward Euler, one step per load step |
| Hydrogen boundary conditions | C = C<sub>env</sub> on the outer boundary and on crack faces (d ≥ d<sub>cr</sub>) |
| Degradation | Langmuir–McLean coverage θ, G<sub>c</sub> = (1 − χθ) G<sub>c</sub>(0) |

Hydrogen transport and the toughness factor are advanced explicitly after each converged load step,
as in the GNN solver. The reaction force is computed from the internal forces and checked against
Clapeyron's theorem, F = 2E<sub>el</sub>/U, in every step.

## Installation

```bash
git clone https://github.com/<user>/phasefield-hydrogen-fe.git
cd phasefield-hydrogen-fe
pip install -r requirements.txt
```

## Usage

Quick test on a structured mesh (a few seconds):

```bash
python fe_pf_hydrogen.py --mesh "" --n 60 --steps 5 --umax 0.05 --out test
```

SENT specimen of the paper (mesh in `mesh/TensionPlate.msh`, 36 517 nodes, h<sub>min</sub> ≈ 1.3 µm):

```bash
mkdir -p results
python fe_pf_hydrogen.py --mesh mesh/TensionPlate.msh --cenv 0.5 --T 300 \
       --umax 0.08 --steps 8 --tol 1e-3 --out results/fe_C0.5_T300
```

All cases of the paper (C<sub>env</sub> = 0, 0.1, 0.5, 1 wt ppm at 300 K and 0.5 wt ppm at 250 K):

```bash
bash scripts/run_paper_cases.sh
```

Up to the peak load each case takes 1–12 min. Each step with crack propagation needs another
0.3–1.5 h, because alternate minimisation converges slowly during unstable growth. Interrupted runs
resume automatically when the same command is repeated.

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--mesh` | `TensionPlate.msh` | gmsh mesh (`""` for a structured test mesh with `--n` divisions) |
| `--gc` | 2.7 | hydrogen-free critical energy release rate G<sub>c</sub>(0) [N/mm] |
| `--ell` | 0.01 | regularisation length ℓ [mm] |
| `--cenv` | 0.5 | environmental hydrogen concentration [wt ppm] |
| `--T` | 300 | temperature [K] |
| `--D`, `--QD` | 0.0127, 5690 | diffusivity at 300 K [mm²/s] and its activation energy [J/mol] |
| `--VH` | 2000 | partial molar volume of hydrogen [mm³/mol] |
| `--chi`, `--dgb` | 0.89, 30000 | damage coefficient and segregation energy [J/mol] (Langmuir–McLean) |
| `--dcr` | 0.95 | damage above which crack faces are exposed to C<sub>env</sub> |
| `--dt` | 10 | time per load step [s] |
| `--umax`, `--steps` | 0.2, 20 | final normalised displacement Û and number of load steps |
| `--tol` | 1e-4 | convergence tolerance on the phase-field update |
| `--omega` | 1.8 | over-relaxation factor of the alternate minimisation |
| `--stop_a` | 0 | stop after the first step with crack length > `stop_a` [mm] (0 = off) |

The displacement is prescribed in the normalised form Û = s·U with s = √(Eℓ/G<sub>c</sub>(0))
(E = 210 GPa, ν = 0.3), so that ΔÛ = 0.01 corresponds to 0.36 µm for the default parameters.

### Output

* `<out>_history.csv`, one row per load step: `U_hat, u_um, F_Nmm, F_clapeyron, a_mm,
  Cmax_over_Cenv, fH_min, sigma_h_max_MPa, stagger_iters, time_s` (`time_s` is the wall-clock time
  since the last start of the run).
* `<out>_stepNNN.npz`: node coordinates `P`, triangles `tri`, displacement `U`, phase field `d`,
  concentration `C`, toughness factor `fH` and hydrostatic stress `sigma_h` (per element).
* `<out>_ckpt.npz`: checkpoint written every 50 staggered iterations, removed when the step converges.

Plot the results:

```bash
python scripts/plot_history.py results/fe_*_history.csv
```

`examples/reference/` contains the histories computed for the paper.

## Citation

If you use this code, please cite the paper above.

## License

MIT, see `LICENSE`.
