# Hybrid multi-fidelity model for aluminum particle combustion

This repository provides a Python implementation of a hybrid
multi-fidelity model for single-particle aluminum combustion in
quiescent O₂/N₂ atmospheres. The model combines a physics-based
reduced-order model (ROM) with three pretrained Gaussian process
regression (GPR) models to predict aluminum evaporation and alumina
deposition rates.

The model predicts the temporal evolution of the aluminum core mass
and condensed alumina mass, as well as the particle burn time.

## Publication

A detailed description of the modeling framework, its development,
and validation is provided in the following publication. If you use
this model in your research, please cite:

Hongchao Chu, Mingren Gao, Alberto Procacci, Fabian Sewerin,
Hesheng Bao, Mahsa Salehi Mobarakeh, M. Reza Kholghy,
Alessandro Parente, and Heinz Pitsch.

**A data-driven physics-based hybrid multi-fidelity model for
aluminum particle combustion.**

*Proceedings of the Combustion Institute*, 2026.

https://doi.org/10.1016/j.proci.2026.106884

## Model updates and reproducibility

### Original implementation (v1.0.0)

The original implementation used to generate all results reported
in the publication is available under the tag
[v1.0.0](https://github.com/Hongchao92/GPR-Al-particle-combustion-/tree/v1.0.0).

For reproduction of the published results, please use this version.

### Updated implementation (main)

The updated implementation incorporates two modifications relative
to the published version:

- **Diffusion coefficient:** In the original ROM, the diffusivity of
  aluminum vapor was approximated by the binary diffusion coefficient
  of Al/O₂. In the updated implementation, the binary diffusion
  coefficient of Al/N₂ is used instead. This alternative approximation
  is motivated by the predominance of nitrogen in air. Both approximations represent
  modeling assumptions.

- **Computational efficiency:** The three GPR models have been
  retrained using fewer training samples to reduce the computational
  cost of model evaluation.

As a result of these modifications, predictions obtained with the
updated implementation may differ from those reported in the
publication.

## Files

Keep these five files in the same directory.

| File | Role |
| --- | --- |
| [single_particle.py](single_particle.py) | Defines the case, advances the particle state and writes the termination time. The hybrid model (HM), including the ROM and the GPR corrections, is included in this file. |
| [compact_gpr.py](compact_gpr.py) | Loads the compact GPR models and rebuilds their Cholesky factors in memory. |
| `gpr_mdot_prime_prime_evap_model_single.joblib` | GPR model for aluminium evaporation correction for both radius regimes. |
| `gpr_mdot_prime_prime_dep_model_s.joblib` | GPR model for alumina deposition correction for an aluminium-core radius below 3 µm. |
| `gpr_mdot_prime_prime_dep_model_b.joblib` | GPR model for alumina deposition correction for an aluminium-core radius of 3 µm or more. |

## Installation and first run

The default case was tested with Python 3.12.4 and the package versions below. All three GPR model files were saved with scikit-learn 1.8.0.

From the directory containing the above five files, run the following commands in a Python 3.12 environment.

```sh
python -m pip install numpy==2.3.1 scipy==1.16.3 numba==0.62.1 scikit-learn==1.8.0 joblib==1.5.2
python single_particle.py
```

The solver loads the trained models automatically. With the default inputs, the aluminium core burned out after **7.547 ms** in the tested environment.

## Case configuration

Edit the case variables near the top of `single_particle.py` and rerun the script. Enter diameters in metres, pressure in pascals and time in seconds.

| Variable | Default | Meaning |
| --- | --- | --- |
| `d_core` | 50.000 × 10⁻⁶ m | Initial aluminium-core diameter |
| `d_total` | 50.008 × 10⁻⁶ m | Initial outer diameter, including the oxide shell |
| `Tp` | 2450 K | Initial particle temperature |
| `Tg` | 300 K | Constant far-field gas temperature |
| `Pambient` | 101325 Pa | Ambient pressure |
| `YO2` | 0.233 | Far-field oxygen mass fraction. Nitrogen supplies the balance. |
| `dt` | 1 × 10⁻⁵ s | Fixed time step |

The initial radial oxide thickness is `(d_total - d_core) / 2`, which is 4 nm for this case.

## Output

Each run overwrites `t_burning.csv` in the **current working directory**. The default case produces the following output.

```csv
t_burning [s]
9.625874504e-03
```

The CSV records the **termination time** in seconds. The console reports the termination reason and remaining aluminium mass. In the default run, `efficiency threshold (within step)` means the aluminium mass reached zero within the final time step. A run can also end without consuming all aluminium if, for example, oxide coverage exceeds 99% or the solver reaches `max_steps`.
