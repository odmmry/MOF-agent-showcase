# Distance source classifier

`trees.json.gz` contains 400 CatBoost trees trained on 82 stable-graph distance statistics. The [exporter](../../../scripts/export_distance_trial.py) checks numerical parity on the development validation and historical prediction sets before writing the model. Inference uses the Python standard library and verifies the uncompressed SHA-256 digest. See [model scope and evaluation](../../../docs/评估方法.md).

Training inputs include experimental and hypothetical structures from [QMOF](https://doi.org/10.6084/m9.figshare.13147324.v18), CoRE MOF and hMOF. See the [training protocol](../../../configs/pu_raw_provider_v5.json) and [source attribution](../pu_stable_v1/ATTRIBUTION.json). The artifact contains learned splits and leaf values, not crystal files.
