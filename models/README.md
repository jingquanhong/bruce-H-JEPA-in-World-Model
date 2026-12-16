# Model Weights

This directory stores project-trained H-JEPA/Flat backbones, future-state readouts and other retained thesis model artifacts. Model cards and protocol links next to the weights point to immutable experimental records in `../results`.

Default inference bundle:
`bruce_hjepa_finish_20261206/common_capture_worldmodels_v1/`

Frozen visual parents:
`bruce_hjepa_thesis_20261204/physical_hierarchy_worldmodels_v2/`

`runs/` receives weights from new local training executions. Training caches live in `../data/training`; logs live in `../logs`; videos and reports live in `../results`. Checkpoint/schema/frozen-parent SHA256 verification remains enabled. A parent model's absolute storage path is provenance, not its content identity.
