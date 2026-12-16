# Project-generated BRUCE Data

- `raw/`: retained project-collected simulation sensor/image HDF5, merged exports, and earlier offline motor/IMU/contact recordings collected during this project. Both success and failure examples remain.
- `training/`: action-aligned observation NPZ files belonging to declared train/validation episodes, plus tensor/latent caches. Dataset membership is recorded in the migration catalog and each immutable experiment protocol.

Downloaded upstream Ant examples and excluded platform-jumping/orange-following datasets were deleted. Source code and learned weights are physically stored elsewhere. Evaluation exports are evidence and must not be appended to training data. Existing real-sensor auxiliary data is not a real obstacle-crossing dataset.

See `../logs/research_layout_20261209/artifact_catalog.json` for original and physical locations, and `../results/experiments/.../protocol.json` for experiment-specific splits. Compatibility links preserve old callers without creating duplicate arrays.
