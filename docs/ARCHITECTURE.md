# `hier_wave_dense_v3` — architecture description (for diagramming)

Everything below is read off the running code: `src/celltype_pipeline/matcher.py` (wrapper: domain
adaptation + gates) and `src/celltype_pipeline/{extract,classifier}.py` (features + the 4-stage tree).
Numbers are the ones this package actually produces — printed by `fit_matcher().summary()` after
fitting on the bundled `data/allen_inhibitory_reference_expanded.csv` + `allen_excitatory_reference.csv`.

---

## 1. One-paragraph summary

A human cortical unit is classified from its **average multichannel spike waveform alone** — no
spike times, no stimulus. Each unit is reduced to a 14-number feature vector (7 peak-channel shape
features + 7 multichannel spread/propagation features), robust-z normalized into a shared space
with a mouse Allen optotagged reference, and pushed through a **4-stage binary decision tree**.
Each node is an independent class-balanced logistic regression trained on the mouse reference,
with its own small forward-selected feature subset. The tree emits five leaves
(`RS_EXC(EXC)`, `FS_EXC`, `FS_PV`, `SST`, `VIP`); three post-hoc distance gates then add a
sixth leaf (`OTHER_INH`) and two confidence flags (`in_dist`, `good_match`).

---

## 2. Boxes (suggested diagram nodes)

Four lanes, left to right or top to bottom. IDs are for wiring the edges in §3.

### Lane A — REFERENCE (fit time, mouse)

| id | label | sub-label / detail | shape |
|---|---|---|---|
| A1 | `allen_inhibitory_reference_expanded.csv` | 659 optotagged mouse units — PV 308 · SST 255 · VIP 96 | data/cylinder |
| A2 | `allen_excitatory_reference.csv` | 4,084 putative excitatory units | data/cylinder |
| A3 | QC filter | `qc_pass == True` **and** `polarity == 1` | process |
| A4 | **somatic QC** | `polarity == 1` (trough deeper than peak) **and** `pre_peak_ratio ≤ 0.25` (no pre-trough hump) — drops axonal / positive / triphasic | process |
| A5 | EXC subsample | n = 300, `random_state = 0` | process |
| A6 | **Reference cloud** | PV **139** · SST **103** · VIP **26** · EXC **300** | store |
| A7 | `fit_harm` | per-feature **median** and **IQR** over the pooled reference (IQR → std if IQR = 0) | process |
| A8 | harmonized reference | robust-z: `(x − median) / IQR`, all 14 features | store |

### Lane B — QUERY (predict time, human Neuropixels)

| id | label | sub-label / detail | shape |
|---|---|---|---|
| B1 | SpikeInterface export dir (**dense**) | `extensions/templates/average.npy` (U,T,C) · `recording_info/probegroup.json` (C,2 µm) · `recording_attributes.json` (fs) · `sorting/unit_ids.npy` | data/cylinder |
| B2 | `validate_si_dir` | template channel count **must equal** probe geometry (sparse export → reject) | decision |
| B3 | `extract_feature_table` | resample to 30 kHz → per unit: 7 shape + 7 multichannel features (+ QC fields) | process |
| B4 | **somatic QC** | identical rule to A4, applied to the query | process |
| B5 | DA source switch | `n_somatic ≥ 25` → fit robust-z on **this subject**; else fall back to the **pooled reference** stats | decision |
| B6 | harmonized query | same robust-z transform, into the shared mouse space | store |

### Shared feature vector (worth its own box between the lanes)

| id | label | contents |
|---|---|---|
| F | **14-feature vector** | **Shape (peak channel, 7):** `trough_to_peak_ms`, `half_width_ms`, `peak_half_width_ms`, `peak_trough_ratio`, `repolarization_slope`, `recovery_slope`, `area_ratio` · **Multichannel (7):** `spatial_spread_um`, `spatial_decay_lambda_um`, `spread_above_um`, `spread_below_um`, `spread_asymmetry`, `velocity_above`, `velocity_below` |

### Lane C — THE 4-STAGE TREE (the part to draw as a tree)

Every stage is the **same estimator**: `median imputer → StandardScaler → LogisticRegression
(class_weight="balanced", max_iter=2000)`. Its feature subset is chosen by **forward selection
(≤ 5 features, ranked by 5-fold stratified CV AUC)** from a stage-specific pool. Every split is
`p ≥ 0.5`.

| id | node | trained on | feature pool | selected features | CV AUC | bal. acc |
|---|---|---|---|---|--:|--:|
| S1 | **FS vs RS** | PV 139 vs (SST+VIP+EXC) 429 | `WIDTH` (3 width features) | `trough_to_peak_ms` | **0.751** | 0.730 |
| S4 | **FS_PV vs FS_EXC** | PV 139 vs EXC 300 | `MULTI` (7) | `velocity_above`, `spatial_decay_lambda_um` | **0.763** | 0.735 |
| S2 | **RS_INH vs RS_EXC** | (SST+VIP) 129 vs EXC 300 | `SHAPE + MULTI` (14) | `recovery_slope`, `trough_to_peak_ms`, `velocity_below`, `area_ratio` | **0.833** | 0.773 |
| S3 | **SST vs VIP** | SST 103 vs VIP 26 | `SHAPE + MULTI` (14) | `spread_above_um`, `velocity_above`, `velocity_below`, `half_width_ms`, `spread_asymmetry` | **0.761** | 0.701 |

Why the pools differ — worth a callout on the diagram:
- **S1 uses width only.** Spike width is the one FS/RS cut that survives the mouse→human shift, so
  the root deliberately ignores the multichannel features.
- **S4 uses multichannel only.** Inside the narrow-spike branch width is ~constant, so PV vs
  fast-spiking excitatory is carried entirely by spatial spread and propagation velocity.

Leaves: `FS_PV`, `FS_EXC`, `RS_EXC(EXC)`, `SST`, `VIP`.

### Lane D — POST-HOC GATES AND FLAGS (applied after the tree)

| id | label | rule | effect |
|---|---|---|---|
| D1 | `in_dist` flag | Stage-1 nearest-neighbour distance in the standardized S1 space ≤ **95th percentile** of the reference's own NN distances | out-of-distribution units are flagged, not dropped — every downstream figure filters on `in_dist` |
| D2 | **OTHER_INH gate** | For units landing on `SST` or `VIP`: Mahalanobis distance (Ledoit–Wolf covariance) in the **S3 feature subspace** to *both* clouds. Radii = 97.5th percentile of each class: **SST 5.05**, **VIP 3.77**. If `d_SST > 5.05` **AND** `d_VIP > 3.77` → relabel **`OTHER_INH`** | catches interneurons the mouse reference has no class for (e.g. LAMP5) instead of forcing them into SST/VIP |
| D3 | `match_dist` / `good_match` | Distance to the **nearest mouse exemplar of the assigned leaf class** in the harmonized space; `good_match = match_dist < 3.5` | per-unit confidence |
| D4 | `ei` map | `FS_PV, SST, VIP, OTHER_INH → I` · `FS_EXC, RS_EXC(EXC) → E` | the reliable output |

### Output

`sample, unit_id, original_cluster_id, ks_label, probe, in_dist, stage1, ei, leaf, match_dist,
maha_sst, maha_vip, good_match` — one row per **somatic** query unit.

Reliability banner (belongs on the diagram): **E/I and FS/PV are reliable; VIP vs SST is
directional only** — a mouse→human domain limit, not a bug.

---

## 3. Edges

```
A1 → A3 → A4 → A6
A2 → A4 → A5 → A6
A6 → A7 → A8 → [S1, S2, S3, S4]        (fit)
A7 → B5                                 (pooled fallback stats)

B1 → B2
B2 --"channels == geometry"--> B3       (else: reject, sparse export)
B3 → B4 → B5 → B6 → S1                  (predict)

F  ⟂ (shared vector consumed by A8 and B6)

S1 --"p < 0.5  → FS"--> S4
S1 --"p ≥ 0.5  → RS"--> S2
S4 --"p < 0.5"--> leaf FS_PV
S4 --"p ≥ 0.5"--> leaf FS_EXC
S2 --"p ≥ 0.5  → RS_EXC"--> leaf RS_EXC(EXC)
S2 --"p < 0.5  → RS_INH"--> S3
S3 --"p < 0.5"--> leaf SST
S3 --"p ≥ 0.5"--> leaf VIP

leaf SST → D2
leaf VIP → D2
D2 --"beyond BOTH radii"--> leaf OTHER_INH
D2 --"inside either"--> keeps SST / VIP

S1 → D1  (in_dist flag, attaches to every unit)
all leaves → D3 (match_dist / good_match) → D4 (ei) → Output
```

---

## 4. Constants worth printing on the diagram

| constant | value | where |
|---|--:|---|
| features consumed | 14 | 7 shape + 7 multichannel |
| somatic QC threshold | `pre_peak_ratio ≤ 0.25`, `polarity == 1` | A4 / B4 |
| max features per stage | 5 | forward selection |
| CV | 5-fold stratified, seed 0 | every stage |
| split threshold | `p ≥ 0.5` | every stage |
| in-distribution percentile | 95th | D1 |
| OTHER_INH percentile | 97.5th (SST 5.05 · VIP 3.77) | D2 |
| `good_match` threshold | `match_dist < 3.5` | D3 |
| per-subject DA minimum | 25 somatic units | B5 |
| EXC reference subsample | 300, seed 0 | A5 |

---

## 5. Starter diagram (Mermaid — renders as-is, edit freely)

```mermaid
flowchart TB
  subgraph REF["REFERENCE · mouse Allen optotag (fit)"]
    A1[("allen_inhibitory_reference_expanded.csv<br/>659 units · PV 308 / SST 255 / VIP 96")]
    A2[("allen_excitatory_reference.csv<br/>4,084 putative EXC")]
    A3["QC filter<br/>qc_pass & polarity==1"]
    A4["somatic QC<br/>polarity==1 & pre_peak_ratio ≤ 0.25"]
    A5["subsample EXC<br/>n=300, seed 0"]
    A6["reference cloud<br/>PV 139 · SST 103 · VIP 26 · EXC 300"]
    A1 --> A3 --> A4
    A2 --> A4 --> A5 --> A6
  end

  subgraph QRY["QUERY · human Neuropixels (predict)"]
    B1[("SpikeInterface dense export<br/>templates (U,T,C) + geometry + fs")]
    B2{"channels == geometry?"}
    B3["extract_feature_table<br/>resample 30 kHz → 14 features"]
    B4["somatic QC<br/>(same rule)"]
    B5{"n_somatic ≥ 25?"}
    B1 --> B2 -- yes --> B3 --> B4 --> B5
    B2 -- "no (sparse)" --> BX["reject dir"]
  end

  H["robust-z harmonization<br/>(x − median) / IQR<br/>mouse ↔ human shared space"]
  A6 --> H
  B5 -- "yes: per-subject stats" --> H
  B5 -- "no: pooled reference stats" --> H

  H --> S1{"S1 · FS vs RS<br/>trough_to_peak_ms<br/>AUC 0.751"}
  S1 -- "FS (p&lt;0.5)" --> S4{"S4 · FS_PV vs FS_EXC<br/>velocity_above, spatial_decay_lambda_um<br/>AUC 0.763"}
  S1 -- "RS (p≥0.5)" --> S2{"S2 · RS_INH vs RS_EXC<br/>recovery_slope, trough_to_peak_ms,<br/>velocity_below, area_ratio<br/>AUC 0.833"}
  S4 --> L1["FS_PV · I"]
  S4 --> L2["FS_EXC · E"]
  S2 -- "RS_EXC" --> L3["RS_EXC(EXC) · E"]
  S2 -- "RS_INH" --> S3{"S3 · SST vs VIP<br/>spread_above_um, velocity_above,<br/>velocity_below, half_width_ms,<br/>spread_asymmetry<br/>AUC 0.761"}
  S3 --> L4["SST · I"]
  S3 --> L5["VIP · I"]

  L4 --> D2{"OTHER_INH gate<br/>Mahalanobis in S3 subspace<br/>d_SST &gt; 5.05 AND d_VIP &gt; 3.77"}
  L5 --> D2
  D2 -- "beyond both" --> L6["OTHER_INH · I"]

  S1 -.-> D1["in_dist flag<br/>NN dist ≤ train p95"]
  L1 & L2 & L3 & L4 & L5 & L6 --> D3["match_dist → good_match &lt; 3.5"]
  D3 --> OUT[("predictions.csv<br/>leaf · ei · in_dist · good_match")]
  D1 -.-> OUT
```

---

## 6. If the diagram needs one visual emphasis

Draw the **tree** (S1 → S4 / S2 → S3) large and central; draw the reference lane, the harmonization
step, and the three gates as smaller feeders around it. The two ideas a reader should take away are
(a) **the root splits on spike width alone** because that is the only cut that transfers between
species, and (b) **every SST/VIP call passes a rejection gate** before it is trusted.
