# Reference data

The classifier is fit on an Allen Institute optotagged **mouse** Neuropixels reference,
aligned to human recordings by per-subject robust-z domain adaptation.

## Files

| file | rows | contents |
|---|---|---|
| `allen_inhibitory_reference_expanded.csv` | 659 | optotagged inhibitory exemplars — **PV 308 · SST 255 · VIP 96** (all rows; the classifier keeps somatic, QC-passed ones → PV 139 / SST 103 / VIP 26) |
| `allen_excitatory_reference.csv` | 4084 | putative excitatory units; the classifier subsamples 300 (seed 0) |

Columns are the waveform + multichannel features produced by `celltype_pipeline/extract.py`
(`peak_channel … velocity_below`), plus label/QC fields (`label_str`, `polarity`, `qc_pass`,
optotag stats). Only `celltype_pipeline.REQUIRED_FEATURES` are used for classification.

## Provenance

- Allen optotagged Neuropixels, PV / SST / VIP Cre lines (single Cre line per session).
- **Inhibitory labels are read directly from the source NWB unit tables** (ground truth),
  not predicted.
- "Expanded" = the original reference (PV 139 / SST 45 / VIP 17 somatic) plus **8 additional
  Allen Sst/Vip sessions**, which corrects the VIP over-calling of the original reference
  (see the main README, *Why this reference*).

## Selection used at fit time (`celltype_pipeline.matcher.load_reference`)

```
inhibitory: rows with qc_pass == True AND polarity == 1.0, then somatic_qc()
excitatory: somatic_qc(), random 300 (random_state=0)
```

## Caveat

Because each Allen session is a single Cre line, **SST and VIP are never co-recorded** — so
SST-vs-VIP is not directly validated within-session and is not fully separable from waveform
alone. Treat VIP/SST subtype fractions as directional. E/I and FS/PV are reliable.
