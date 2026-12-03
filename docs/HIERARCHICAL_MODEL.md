# `hier_wave_dense_v3` — the hierarchical model

The classifier itself: the 4-stage decision tree and the gates that act on its leaves. Input and
output are stated as single boxes; the surrounding pipeline (SI export → feature extraction →
robust-z harmonization → downstream figures) is documented in `ARCHITECTURE.md`.

This describes the **current model only**.

---

## Input

One unit → a **14-number vector**, robust-z normalized into the shared mouse space.

| group | features |
|---|---|
| **Shape** (peak channel, 7) | `trough_to_peak_ms`, `half_width_ms`, `peak_half_width_ms`, `peak_trough_ratio`, `repolarization_slope`, `recovery_slope`, `area_ratio` |
| **Multichannel** (7) | `spatial_spread_um`, `spatial_decay_lambda_um`, `spread_above_um`, `spread_below_um`, `spread_asymmetry`, `velocity_above`, `velocity_below` |

Named pools the stages draw from: `WIDTH` = the 3 width features · `MULTI` = the 7 multichannel
features · `SHAPE + MULTI` = all 14.

---

## The tree

```
                          unit (14 features)
                                 │
                    ┌────────────┴────────────┐
                    │   S1 · FS vs RS         │   pool: WIDTH
                    └────────────┬────────────┘
                 p < 0.5 (FS)    │    p ≥ 0.5 (RS)
              ┌──────────────────┴──────────────────┐
              │                                     │
   ┌──────────┴──────────┐              ┌───────────┴───────────┐
   │ S4 · FS_PV vs FS_EXC│  pool: MULTI │ S2 · RS_INH vs RS_EXC │  pool: SHAPE+MULTI
   └──────────┬──────────┘              └───────────┬───────────┘
       p<0.5  │  p≥0.5                      p<0.5   │   p≥0.5
        ┌─────┴─────┐                    ┌──────────┴─────┐
     FS_PV       FS_EXC                  │            RS_EXC(EXC)
       (I)          (E)                  │                (E)
                              ┌──────────┴──────────┐
                              │  S3 · SST vs VIP    │  pool: SHAPE+MULTI
                              └──────────┬──────────┘
                                  p<0.5  │  p≥0.5
                                    ┌────┴────┐
                                   SST       VIP
                                   (I)       (I)
                                    └────┬────┘
                                         │
                            ┌────────────┴────────────┐
                            │  OTHER_INH gate         │
                            │  (Mahalanobis, S3 space)│
                            └────────────┬────────────┘
                                beyond BOTH clouds
                                         │
                                    OTHER_INH (I)
```

---

## Node specification

Every node is the **same estimator**:

```
median imputer → StandardScaler → LogisticRegression(class_weight="balanced", max_iter=2000, seed 0)
```

Its feature subset is chosen by **forward selection**, adding one feature at a time (≤ 5) and
keeping the set that maximizes **5-fold stratified CV AUC**. Every split is `p ≥ 0.5`.

| node | separates | trained on | pool | selected features | CV AUC | bal. acc |
|---|---|---|---|---|--:|--:|
| **S1** | FS vs RS | PV 139 vs (SST+VIP+EXC) 429 | `WIDTH` (3) | `trough_to_peak_ms` | **0.751** | 0.730 |
| **S4** | FS_PV vs FS_EXC | PV 139 vs EXC 300 | `MULTI` (7) | `velocity_above`, `spatial_decay_lambda_um` | **0.763** | 0.735 |
| **S2** | RS_INH vs RS_EXC | (SST+VIP) 129 vs EXC 300 | `SHAPE + MULTI` (14) | `recovery_slope`, `trough_to_peak_ms`, `velocity_below`, `area_ratio` | **0.833** | 0.773 |
| **S3** | SST vs VIP | SST 103 vs VIP 26 | `SHAPE + MULTI` (14) | `spread_above_um`, `velocity_above`, `velocity_below`, `half_width_ms`, `spread_asymmetry` | **0.761** | 0.701 |

The nodes are **independent binary models**, not a joint objective: each is fit on exactly the two
reference groups it has to separate, and a unit only ever reaches a node if the node above sent it
there. Training counts come from the somatic-QC'd reference (PV 139 · SST 103 · VIP 26 · EXC 300).

### Why the pools differ

- **S1 uses width only.** Spike width is the one FS/RS cut that survives the mouse→human domain
  shift, so the root deliberately ignores the multichannel features that do not transfer.
- **S4 uses multichannel only.** Inside the narrow-spike branch width is ~constant by construction,
  so PV vs fast-spiking excitatory is carried entirely by spatial spread and propagation velocity.
- **S2 and S3 use everything**, because neither shape nor propagation alone separates those pairs.

---

## Gates and flags acting on the tree

| id | applies to | rule | effect |
|---|---|---|---|
| **in_dist** | every unit | Stage-1 nearest-neighbour distance in the standardized S1 space ≤ **95th percentile** of the reference's own NN distances | flag, not a filter — every downstream analysis selects on it |
| **OTHER_INH gate** | leaves `SST`, `VIP` | Mahalanobis distance (Ledoit–Wolf covariance) in the **S3 feature subspace** to each cloud. Radii = 97.5th percentile: **SST 5.05**, **VIP 3.77**. If `d_SST > 5.05` **AND** `d_VIP > 3.77` → relabel | adds a 6th leaf `OTHER_INH`; catches interneurons the reference has no class for (e.g. LAMP5) instead of forcing them into SST/VIP |
| **match_dist / good_match** | every leaf | distance to the nearest mouse exemplar **of the assigned leaf class** in the harmonized space; `good_match = match_dist < 3.5` | per-unit confidence score |

---

## Output

Six leaves and their E/I mapping:

| leaf | E/I |
|---|---|
| `RS_EXC(EXC)` | E |
| `FS_EXC` | E |
| `FS_PV` | I |
| `SST` | I |
| `VIP` | I |
| `OTHER_INH` | I |

Per unit: `in_dist`, `stage1` (FS/RS), `leaf`, `ei`, `match_dist`, `maha_sst`, `maha_vip`,
`good_match`.

**Reliability:** E/I and FS/PV are reliable. **VIP vs SST is directional only** — a mouse→human
domain limit, driven by S3 being trained on just 26 VIP exemplars.

---

## Constants

| constant | value | where |
|---|--:|---|
| input features | 14 | 7 shape + 7 multichannel |
| max features per node | 5 | forward selection |
| CV | 5-fold stratified, seed 0 | every node |
| split threshold | `p ≥ 0.5` | every node |
| class weighting | balanced | every node |
| in-distribution percentile | 95th | `in_dist` |
| OTHER_INH percentile | 97.5th (SST 5.05 · VIP 3.77) | gate |
| `good_match` threshold | `match_dist < 3.5` | flag |

---

## Starter diagram (Mermaid)

```mermaid
flowchart TB
  IN[("unit · 14 features<br/>7 shape + 7 multichannel<br/>robust-z, shared mouse space")]

  IN --> S1{"<b>S1 · FS vs RS</b><br/>pool: WIDTH<br/>trough_to_peak_ms<br/>AUC 0.751 · 139 vs 429"}

  S1 -- "FS (p &lt; 0.5)" --> S4{"<b>S4 · FS_PV vs FS_EXC</b><br/>pool: MULTI<br/>velocity_above,<br/>spatial_decay_lambda_um<br/>AUC 0.763 · 139 vs 300"}
  S1 -- "RS (p ≥ 0.5)" --> S2{"<b>S2 · RS_INH vs RS_EXC</b><br/>pool: SHAPE+MULTI<br/>recovery_slope, trough_to_peak_ms,<br/>velocity_below, area_ratio<br/>AUC 0.833 · 129 vs 300"}

  S4 -- "p &lt; 0.5" --> L1["<b>FS_PV</b> · I"]
  S4 -- "p ≥ 0.5" --> L2["<b>FS_EXC</b> · E"]

  S2 -- "RS_EXC (p ≥ 0.5)" --> L3["<b>RS_EXC(EXC)</b> · E"]
  S2 -- "RS_INH (p &lt; 0.5)" --> S3{"<b>S3 · SST vs VIP</b><br/>pool: SHAPE+MULTI<br/>spread_above_um, velocity_above,<br/>velocity_below, half_width_ms,<br/>spread_asymmetry<br/>AUC 0.761 · 103 vs 26"}

  S3 -- "p &lt; 0.5" --> L4["<b>SST</b> · I"]
  S3 -- "p ≥ 0.5" --> L5["<b>VIP</b> · I"]

  L4 --> G{"<b>OTHER_INH gate</b><br/>Mahalanobis in S3 subspace<br/>d_SST &gt; 5.05 AND d_VIP &gt; 3.77"}
  L5 --> G
  G -- "beyond both clouds" --> L6["<b>OTHER_INH</b> · I"]

  S1 -.-> F1["in_dist<br/>NN dist ≤ train p95"]
  L1 & L2 & L3 & L4 & L5 & L6 --> F2["match_dist → good_match &lt; 3.5"]
```

Every node carries the same estimator box:
`median impute → standardize → balanced logistic regression`, features by forward selection
(≤ 5, 5-fold CV AUC).
