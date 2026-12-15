# ActMOF measured source snapshot

Repository: https://github.com/deep-synthesis/ActMOF

Pinned commit: `f1733f05bf8f18a585d50088b8aae3f86a2c5078` (2026-10-12).
Retrieved and checked: 2026-11-12. MIT license retained in LICENSE.

Citation: Sheng, H.; Liang, S.; Coyle, R. A.; Pal, S. C.; Walther, P.; Feng, B.; Ding, X.; Lin, N.; Zheng, Z. *ActMOF: Mapping Reticular Synthesis through Active Learning.* Original MOF-321 experiments: Zheng et al., *ChatGPT Research Group for Optimizing the Crystallinity of MOFs and COFs*, ACS Central Science 2023, 9, 2161–2170. No unverified DOI added.

The snapshot includes `data/anchors_mof321.csv`, `docs/data_dictionary.md`, the six wet-lab campaign CSVs, their README, and the license. The 6.1 million condition landscape includes model-emulated outcomes and is deliberately excluded. The pinned CSV SHA256 is `9e8425cbf565db070e2bb2e46d34ddfe0405a09eeefd7c4942691c8dd4e35c5f`.

96 recorded rows contain 95 unique conditions: row 31 repeats row 26 exactly and is excluded from the derived cases. This is not treated as an independent replication. 28 unique rows report q=0; 67 q>0. q is a condition-specific PXRD crystallinity index, not yield, purity, a calibrated synthesis probability, or a structure-level failure label. Some positive q rows have weak reflections: no new binary quality threshold is imposed.

Units are checked against the data dictionary: stock solutions 100 mg/mL, each stock/water code step 0.1 mL, hold-time step 5 minutes, temperature step 5 °C, linker amount 1 mmol. The exact linker identity and full workup are not inferred from the anchor CSV.

All derived cases have `synthesis_outcome=unknown`, draft expert status, measured observations, row-level references and `retrieval_scope=same_material`. Candidate metadata must explicitly declare `material_id=MOF-321` to retrieve them; identity remains user-declared. Up to two examples of each observation kind are returned to avoid hiding no-product records. Selection is illustrative, not recipe-distance search, causal comparison, or proposed experimental instructions. The database contains one material across many conditions, not 95 independent MOF chemistries.

Rebuild to a fresh output:

```bash
.venv/bin/python scripts/build_synthesis_knowledge.py --output outputs/actmof-rebuilt.jsonl
```

The builder checks the pinned source hash and code/unit consistency. The checked-in derived file is `knowledge/actmof_measured_cases.jsonl`.

## Six validation campaigns added on 2026-11-12

`campaigns/` contains CAU-10, CAU-23, MIL-160, MIL-53-muc, MTV-MIL-160 and MTV-MOF-303: 12 completed measurements each, 72 total. These add 5 q=0 and 67 positive-q observations. With MOF-321 the derived corpus contains 167 observations across seven Al-based materials, including 33 q=0. This is not broad coverage across metal chemistries.

The validation scale is one tenth of the anchor scale: stock/water code steps are 0.01 mL, linker amount 0.1 mmol; time/temperature steps remain 5 minutes/5 °C. Only `q`, `intensity` and `fwhm` are measured observation fields. `predicted_q_mean`, `predicted_q_sd`, acquisition values and proposal-calibration notes are retained only in the raw source CSVs, not imported as measured evidence. q magnitudes are not ranked across materials. Rebuild:

```bash
.venv/bin/python scripts/build_synthesis_knowledge.py \
  --campaigns knowledge/sources/actmof/campaigns --output outputs/actmof-campaigns-rebuilt.jsonl
```

The checked-in campaign cases are `knowledge/actmof_campaign_cases.jsonl`. All have the same draft and condition-specific scope as the anchors. Full linker identities, mixed-linker ratios and workup are not inferred from names. Only explicit same-material metadata retrieves them.
