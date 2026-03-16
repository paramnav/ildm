## Ozone WP1 Example

This folder implements a WP1 manifold-learning example for a simplified ozone photochemistry system.

The learned chart is

- Input coordinates: v = (O3, O2)
- Output state: Psi_O3(v) = (O_eq(O2,O3), O2, O3)
- Photostationary relation: O_eq = J * O3 / (k1 * O2 + k3 * O3)

### Files

- projection_ozone.py
  - Defines Psi_O3 and data-generation utilities.
- train_psi_ozone.py
  - Trains a DNN to learn Psi_O3.
- psi_ozone_data_study.py
  - Sweeps training-set sizes and logs error/epoch trends.

### Run

From the repository root:

python ozone_example/train_psi_ozone.py

Optional study:

python ozone_example/psi_ozone_data_study.py
