## Example: Run training with custom parameters

To study how many points are required for good training, you can run:

```
python train_psi_torus.py --n_samples 5000 --max_epochs 1000 --val_loss_threshold 1e-4
```

This allows you to set the number of training points, maximum epochs, and early stopping threshold.

For automated batch runs and result analysis, see psi_torus_data_study.py.
