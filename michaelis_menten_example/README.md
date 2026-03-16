## Michaelis-Menten WP1 Example

This folder implements a WP1 manifold-learning example for a Michaelis-Menten type fast-slow system.

The learned chart is

- Input coordinates: v = (S, P)
- Output state: Psi_MM(v) = (S, C_eq(S), P)
- Quasi-steady relation: C_eq(S) = E_total * S / (K_M + S)

### Files

- projection_michaelis_menten.py
  - Defines Psi_MM and data-generation utilities.
- train_psi_michaelis_menten.py
  - Trains a DNN to learn Psi_MM.
- psi_mm_data_study.py
  - Sweeps training-set sizes and logs error/epoch trends.

### Run

From the repository root:

python michaelis_menten_example/train_psi_michaelis_menten.py

Optional study:

python michaelis_menten_example/psi_mm_data_study.py
