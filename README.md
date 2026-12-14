# Manifold-Invariant Surrogate for Si-C-O Chemical Equilibrium

Standalone PyTorch implementation of the manifold-invariant, analytically hard-gated
piecewise-expert equilibrium chemistry surrogate for the Si-C-O system at 1 atm.

## Files

- `thermophysics.yaml`: NASA-9 thermophysical data for O2, SiO, CO, SiC(b), and SiO2.
- `StoichiometricManifold.py`: Reduced invariant input encoding and linear stoichiometric decoder.
- `Physics.py`: Direct Cantera VCS Gibbs energy minimization wrapper.
- `invariant_gas.py` / `invariant_gas_table.npz`: Three-phase invariant gas apex tabulation.
- `dataset_factory.py`: Stratified equilibrium dataset generator (HDF5).
- `neural_net.py`: TorchScript-compilable piecewise-expert surrogate with feasibility projection.
- `train.py`: Supervised log-space training and TorchScript export (`scripted_model.pt`).
- `evaluate.py`: Verification against unseen Cantera equilibria and throughput benchmark.

## Requirements

```bash
pip install -r requirements.txt
```

## Quickstart

```bash
# 1. (Optional) Regenerate the invariant-gas apex lookup table (already included)
python invariant_gas.py --out invariant_gas_table.npz

# 2. Generate the 1M-sample training dataset
python dataset_factory.py --n_samples 1000000 --workers 16 --output_file data/dataset_1M.h5

# 3. Train the surrogate (500 epochs, FP32 experts / FP64 constraints) and export TorchScript
python train.py --dataset data/dataset_1M.h5 --out_dir runs/sic_surrogate

# 4. Evaluate on 1M unseen test states and benchmark throughput
python evaluate.py --run_dir runs/sic_surrogate --n_test 1000000 --workers 16 --benchmark
```
