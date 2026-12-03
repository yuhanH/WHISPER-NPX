# celltype-matching

Classify Neuropixels single units into cortical cell types from their **average spike waveform
and multichannel footprint**. Units are matched to an Allen Institute **optotagged mouse
reference** (PV / SST / VIP and putative excitatory cells), with per-recording domain
adaptation so the method can be applied to human recordings.

| leaf | meaning | E/I |
|---|---|:-:|
| `RS_EXC(EXC)` | regular-spiking excitatory | E |
| `FS_EXC` | fast-spiking excitatory | E |
| `FS_PV` | fast-spiking PV interneuron | I |
| `SST` | SST interneuron | I |
| `VIP` | VIP interneuron | I |
| `OTHER_INH` | inhibitory, but not a confident SST or VIP match | I |

> **Reliability.** E/I and FS/PV calls transfer well from mouse to human. SST vs VIP is
> directional only. Stage 3 is trained on 26 VIP cases, and SST and VIP are not
> co-recorded in the Allen sessions.


## Install

```bash
pip install -e .
```

Dependencies: numpy, pandas, scipy, scikit-learn. SpikeInterface is **not** required — the
exported `.npy` / `.json` files are read directly.

## Quick start

### Command line

```bash
# dense SpikeInterface export directories
celltype-classify --si /data/SAMPLE_g0_imec0_KS4_dense --out predictions.csv

# or feature tables made with extract_feature_table (one recording per CSV; file name = sample name)
celltype-classify --features rec1_features.csv rec2_features.csv --out predictions.csv
```


## Input

Classification needs only the **average multichannel template of each unit + probe geometry**:

| input | shape | meaning |
|---|---|---|
| `templates` | `(n_units, n_samples, n_channels)` | average waveform per unit (µV), on **all** probe channels |
| `positions` | `(n_channels, 2)` | contact x, y (µm) |
| `fs` | float | sampling rate (Hz); resampled to 30 kHz internally |
| `unit_ids` | `(n_units,)`, optional | sorter unit ids |

A SpikeInterface export directory must contain:

```
extensions/templates/average.npy          # (units, time, channels) — channels == geometry
recording_info/probegroup.json
recording_info/recording_attributes.json
sorting/unit_ids.npy                      # or sorting/numpysorting_info.json
sorting/properties/*                      # optional: original_cluster_id, KSLabel
```

The export must be dense.


## Output

One row per **somatic** unit (non-somatic units are dropped). Kilosort "mua" clusters are **not** removed

| column | meaning |
|---|---|
| `sample`, `unit_id`, `original_cluster_id`, `ks_label`, `probe` | identity |
| `in_dist` | unit lies inside the reference's spike-width range — **use only `in_dist == True` calls** |
| `stage1` | `FS` / `RS` branch of the tree |
| `leaf`, `ei` | cell-type call and its E/I class |
| `match_dist`, `good_match` | distance to the nearest reference exemplar of the called class; `good_match = match_dist < 3.5` |
| `maha_sst`, `maha_vip` | Stage-3 Mahalanobis distance to the SST / VIP clouds (SST/VIP/OTHER_INH calls only) |

## Citation

<!-- TODO: add "If you use this package, please cite: ..." once the paper or preprint is out. -->

The reference is derived from the Allen Brain Observatory Visual Coding Neuropixels dataset:

Siegle, J. H., Jia, X., Durand, S., et al. (2021). Survey of spiking in the mouse visual system
reveals functional hierarchy. *Nature*, 592, 86–92.

## License

Code: MIT (see [`LICENSE`](LICENSE)). The reference tables in `src/celltype_pipeline/data/` are
derived from Allen Institute data and are subject to the Allen Institute's terms of use.
