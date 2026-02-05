## Computing Covariant Lyapunov Vectors

This code computes CLVs for various dynamical systems, with a focus on the SCS
rate network model.

To run:
```
python3 -m tests.scs_minimal
```

This generates a `.npz` in `data/`. To verify the mathematical accuracy of the
calculated CLVs (such as unit norm and covariance), run the following:
```
python3 -m tests.verifications data/[generated_file.npz]
```

