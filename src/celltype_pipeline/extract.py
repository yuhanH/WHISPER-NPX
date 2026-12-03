"""Waveform and multichannel feature extraction.

The same code is run on the mouse reference and on the query recordings, so the
feature values are comparable between the two.

Input per recording/probe:
    templates  (n_units, n_samples, n_channels)  average waveform per unit
    positions  (n_channels, 2)                   contact x, y in um
    fs         sampling rate in Hz
    unit_ids   optional, defaults to 0..n_units-1

Spike times are not needed.

Contents:
    feature lists and somatic_qc()
    extract_features()             one unit
    extract_feature_table()        all units of one probe
    load_si_probe(), extract_si_dirs(), find_si_dirs(), validate_si_dir(),
    process_sample()               helpers for SpikeInterface export folders
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


# Feature sets used by the classifier. The names match the columns produced below.
SHAPE = ["trough_to_peak_ms", "half_width_ms", "peak_half_width_ms",
         "peak_trough_ratio", "repolarization_slope", "recovery_slope", "area_ratio"]
SPREAD = ["spatial_spread_um", "spatial_decay_lambda_um", "spread_above_um",
          "spread_below_um", "spread_asymmetry"]
VEL = ["velocity_above", "velocity_below"]
MULTI = SPREAD + VEL                         # multichannel features
WIDTH = ["trough_to_peak_ms", "half_width_ms", "peak_half_width_ms"]  # used for FS vs RS

QC_FIELDS = ["polarity", "pre_peak_ratio"]   # columns somatic_qc needs
REQUIRED_FEATURES = list(dict.fromkeys(SHAPE + MULTI))   # 14 features
REQUIRED_COLUMNS = REQUIRED_FEATURES + QC_FIELDS
PP_TH = 0.25                                 # max pre-trough peak / trough depth


def somatic_qc(df, pp_th=PP_TH):
    """Keep units that look somatic.

    polarity == 1 means the trough is larger than the peak, and pre_peak_ratio <= pp_th
    means there is no large positive bump before the trough. Positive-going and
    triphasic units (mostly axonal) are removed. The same rule is used for the
    reference and the query data.
    """
    for c in QC_FIELDS:
        if c not in df.columns:
            raise KeyError(f"somatic_qc needs column '{c}' (run feature extraction first)")
    return df[(df["polarity"] == 1.0) & (df["pre_peak_ratio"] <= pp_th)].copy()


# All columns written by extract_features, in a fixed order.
SHAPE_FEATURES = [
    "trough_to_peak_ms", "half_width_ms", "peak_trough_ratio",
    "repolarization_slope", "recovery_slope", "pre_peak_ratio",
    "polarity", "pos_neg_ratio", "amplitude_uv",
]
SHAPE_FEATURES += [
    "peak_half_width_ms", "recovery_time_ms", "neg_area", "pos_area",
    "area_ratio", "depolarization_slope", "tail_slope",
]
SPATIAL_FEATURES = [
    "spatial_spread_um", "spread_extent_um", "footprint_n_ch",
    "spatial_decay_lambda_um", "spread_above_um", "spread_below_um",
    "spread_asymmetry", "velocity_above", "velocity_below", "n_rows_footprint",
]
ALL_FEATURES = SHAPE_FEATURES + SPATIAL_FEATURES

# Length of the exported peak-channel waveform (samples at 30 kHz) and how many
# samples are kept before the trough. Only used for plotting.
WAVE_EXPORT_N = 90
WAVE_EXPORT_PRE = 30


def _upsample(wf, fs, factor=10):
    """Cubic-spline upsampling, for sub-sample timing."""
    n = wf.shape[0]
    t = np.arange(n)
    t_up = np.linspace(0, n - 1, n * factor)
    return interp1d(t, wf, kind="cubic")(t_up), fs * factor


def _peak_channel(template):
    ptp = template.max(axis=0) - template.min(axis=0)
    return int(np.argmax(ptp)), ptp


def _half_width(wf_up, fs_up, trough_idx):
    """Width of the trough at half its depth, in ms."""
    trough_val = wf_up[trough_idx]
    if trough_val >= 0:
        return np.nan
    half = trough_val / 2.0
    left = trough_idx
    while left > 0 and wf_up[left] < half:
        left -= 1
    right = trough_idx
    while right < len(wf_up) - 1 and wf_up[right] < half:
        right += 1
    return (right - left) / fs_up * 1e3


# Single-channel shape features (peak channel)

def waveform_shape_features(wf, fs, upsample=10):
    f = {}
    wf_up, fs_up = _upsample(wf, fs, upsample)

    imin = int(np.argmin(wf_up))
    imax = int(np.argmax(wf_up))
    neg_amp = abs(wf_up[imin])
    pos_amp = abs(wf_up[imax])

    # 1 for negative-going spikes (usual somatic shape), -1 for positive-going
    f["polarity"] = 1.0 if neg_amp >= pos_amp else -1.0
    f["pos_neg_ratio"] = pos_amp / neg_amp if neg_amp > 0 else np.nan

    # Trough = global minimum. Peak = maximum within 1 ms after the trough; searching
    # the whole tail lets late noise in low-SNR templates stretch the duration, and the
    # 1 ms window agrees better with Allen's waveform_duration.
    trough_idx = imin
    win = int(round(1.0e-3 * fs_up))  # 1 ms in upsampled samples
    hi = min(wf_up.size, trough_idx + win + 1)
    after = wf_up[trough_idx:hi]
    peak_idx = trough_idx + (int(np.argmax(after)) if after.size > 1 else 0)
    trough_val = wf_up[trough_idx]
    peak_val = wf_up[peak_idx]

    f["trough_to_peak_ms"] = (peak_idx - trough_idx) / fs_up * 1e3
    f["half_width_ms"] = _half_width(wf_up, fs_up, trough_idx)
    f["peak_trough_ratio"] = (peak_val / abs(trough_val)) if trough_val != 0 else np.nan
    f["amplitude_uv"] = float(wf_up.max() - wf_up.min())

    if peak_idx > trough_idx + 1:
        seg = wf_up[trough_idx:peak_idx + 1]
        t = np.arange(seg.size) / fs_up * 1e3
        f["repolarization_slope"] = float(np.polyfit(t, seg, 1)[0])
    else:
        f["repolarization_slope"] = np.nan

    if peak_idx < wf_up.size - 2:
        seg = wf_up[peak_idx:]
        t = np.arange(seg.size) / fs_up * 1e3
        f["recovery_slope"] = float(np.polyfit(t, seg, 1)[0])
    else:
        f["recovery_slope"] = np.nan

    before = wf_up[:trough_idx]
    pre_peak = before.max() if before.size else 0.0
    f["pre_peak_ratio"] = pre_peak / abs(trough_val) if trough_val != 0 else np.nan

    # Width of the repolarization peak at half its height, ms
    if peak_val > 0:
        half = peak_val / 2.0
        l = peak_idx
        while l > 0 and wf_up[l] > half:
            l -= 1
        r = peak_idx
        while r < wf_up.size - 1 and wf_up[r] > half:
            r += 1
        f["peak_half_width_ms"] = (r - l) / fs_up * 1e3
    else:
        f["peak_half_width_ms"] = np.nan

    # Time from the peak until the signal falls below 10% of the peak, ms
    thr = 0.1 * peak_val
    rec = np.nan
    if peak_val > 0:
        tail = wf_up[peak_idx:]
        below = np.where(tail < thr)[0]
        if below.size:
            rec = below[0] / fs_up * 1e3
    f["recovery_time_ms"] = rec

    # Area of the positive part over the area of the negative part
    dt = 1.0 / fs_up
    neg_area = float(-np.sum(wf_up[wf_up < 0]) * dt)
    pos_area = float(np.sum(wf_up[wf_up > 0]) * dt)
    f["neg_area"] = neg_area
    f["pos_area"] = pos_area
    f["area_ratio"] = pos_area / neg_area if neg_area > 0 else np.nan

    # Slope over the 1 ms before the trough, uV/ms
    if trough_idx > 1:
        seg = wf_up[max(0, trough_idx - win): trough_idx + 1]
        t = np.arange(seg.size) / fs_up * 1e3
        f["depolarization_slope"] = float(np.polyfit(t, seg, 1)[0]) if seg.size > 1 else np.nan
    else:
        f["depolarization_slope"] = np.nan

    # Slope of the last 0.5 ms of the template
    tail_n = int(round(0.5e-3 * fs_up))
    if wf_up.size > tail_n + 1:
        seg = wf_up[-tail_n:]
        t = np.arange(seg.size) / fs_up * 1e3
        f["tail_slope"] = float(np.polyfit(t, seg, 1)[0])
    else:
        f["tail_slope"] = np.nan
    return f


# Multichannel features

# A channel is counted in the footprint if its peak-to-peak amplitude is at least
# this fraction of the peak channel's.
AMP_THRESH = 0.12
# Dense templates cover the whole probe. In low-SNR units some distant channels pass
# AMP_THRESH by chance, and because spread is weighted by squared distance they can
# dominate it. So the footprint is grown row by row from the peak depth and stops at
# the first row with no channel above threshold, or at a depth gap larger than this.
DEPTH_GAP_UM = 60.0


def _contiguous_depth_mask(amp_norm, y, peak_ch, amp_thresh, gap_um=DEPTH_GAP_UM):
    """Channels above threshold in the unbroken run of depth rows around the peak channel."""
    sel = np.zeros_like(amp_norm, dtype=bool)
    sel[peak_ch] = True
    depths = np.unique(np.round(y, 1))
    peak_depth = round(float(y[peak_ch]), 1)
    # go up, then down, one depth row at a time
    for direction in (+1, -1):
        order = depths[depths > peak_depth] if direction > 0 else depths[depths < peak_depth][::-1]
        prev = peak_depth
        for d in order:
            if abs(d - prev) > gap_um + 1e-6:
                break
            row = np.isclose(y, d)
            if not (amp_norm[row] >= amp_thresh).any():
                break
            sel |= row & (amp_norm >= amp_thresh)
            prev = d
    return sel


def _weighted_slope(x, t, w):
    """Weighted least-squares slope dx/dt."""
    m = np.isfinite(x) & np.isfinite(t) & np.isfinite(w) & (w > 0)
    if m.sum() < 3 or np.ptp(t[m]) == 0:
        return np.nan
    x, t, w = x[m], t[m], w[m]
    W = w / w.sum()
    tbar = np.sum(W * t); xbar = np.sum(W * x)
    denom = np.sum(W * (t - tbar) ** 2)
    if denom == 0:
        return np.nan
    return float(np.sum(W * (t - tbar) * (x - xbar)) / denom)


def _row_velocity(f, template, y, amp, amp_norm, sel, peak_ch, fs, upsample,
                  amp_thresh):
    """Trough timing across depth, above and below the peak channel.

    For each depth row in the footprint the channels are averaged (weighted by
    amplitude) and the trough time is found on the upsampled waveform. Trough time is
    then regressed on depth, separately for rows above and below the peak, weighted by
    row amplitude and forced through (0, 0) at the peak row.

    Despite the name, velocity_above / velocity_below are this slope (time per
    distance, ms/mm), not a speed: a larger magnitude means slower spread. Depth is
    signed (positive = larger y than the peak channel), so a trough that arrives later
    farther from the peak gives a positive slope above and a negative slope below.
    """
    depths = np.round(y, 1)
    peak_depth = round(float(y[peak_ch]), 1)
    rows = []
    for d in np.unique(depths):
        chans = np.where(sel & (depths == d))[0]
        if chans.size == 0:
            continue
        w = amp[chans]
        wf = np.average(template[:, chans], axis=1, weights=w if w.sum() > 0 else None)
        wf_up, fs_up = _upsample(wf, fs, upsample)
        t_trough = np.argmin(wf_up) / fs_up * 1e3
        rows.append((d - peak_depth, t_trough, np.max(amp[chans])))
    if not rows:
        f["velocity_above"] = f["velocity_below"] = np.nan
        f["n_rows_footprint"] = 0
        return
    rows = np.array(rows)
    dep, tt, aw = rows[:, 0], rows[:, 1], rows[:, 2]
    # trough times relative to the peak row
    pk = np.argmin(np.abs(dep))
    tt = tt - tt[pk]
    f["n_rows_footprint"] = int(len(rows))
    up = dep > 0; dn = dep < 0
    # slope in ms/um, x1000 -> ms/mm
    f["velocity_above"] = _weighted_slope(
        np.r_[0.0, tt[up]], np.r_[0.0, dep[up]], np.r_[aw.max(), aw[up]]) * 1e3
    f["velocity_below"] = _weighted_slope(
        np.r_[0.0, tt[dn]], np.r_[0.0, dep[dn]], np.r_[aw.max(), aw[dn]]) * 1e3


def spatial_features(template, positions, fs, peak_ch, ptp, upsample=10,
                     amp_thresh=AMP_THRESH):
    f = {}
    n_ch = template.shape[1]
    peak_pos = positions[peak_ch]
    dist = np.linalg.norm(positions - peak_pos, axis=1)

    amp = ptp.astype(float)
    amp_norm = amp / amp.max() if amp.max() > 0 else amp
    y = positions[:, 1] - peak_pos[1]

    # channels in the footprint around the peak channel
    sel = _contiguous_depth_mask(amp_norm, positions[:, 1], peak_ch, amp_thresh)

    f["footprint_n_ch"] = int(np.sum(amp_norm >= 0.5))
    # amplitude-weighted RMS distance from the peak channel, footprint only
    if amp[sel].sum() > 0:
        f["spatial_spread_um"] = float(np.sqrt(np.average(dist[sel] ** 2, weights=amp[sel])))
    else:
        f["spatial_spread_um"] = np.nan

    # depth range of rows whose largest channel is at least half the peak amplitude
    depths_rel = np.round(y, 1)
    half_rows = []
    for d in np.unique(depths_rel[sel]):
        ch = np.where(sel & (depths_rel == d))[0]
        if ch.size and amp_norm[ch].max() >= 0.5:
            half_rows.append(d)
    f["spread_extent_um"] = float(max(half_rows) - min(half_rows)) if len(half_rows) >= 1 else 0.0

    # length constant of an exponential fit of amplitude against distance
    mask = sel & (amp_norm > 0.0)
    if mask.sum() >= 3:
        try:
            slope = np.polyfit(dist[mask], np.log(amp_norm[mask] + 1e-9), 1)[0]
            f["spatial_decay_lambda_um"] = float(-1.0 / slope) if slope < 0 else np.nan
        except Exception:
            f["spatial_decay_lambda_um"] = np.nan
    else:
        f["spatial_decay_lambda_um"] = np.nan

    # amplitude-weighted mean distance above and below the peak channel
    above, below = sel & (y > 0), sel & (y < 0)
    sp_above = float(np.average(np.abs(y[above]), weights=amp[above])) if above.any() and amp[above].sum() > 0 else 0.0
    sp_below = float(np.average(np.abs(y[below]), weights=amp[below])) if below.any() and amp[below].sum() > 0 else 0.0
    f["spread_above_um"] = sp_above
    f["spread_below_um"] = sp_below
    denom = sp_above + sp_below
    f["spread_asymmetry"] = (sp_above - sp_below) / denom if denom > 0 else np.nan

    # trough timing across depth (Jia et al. 2019); see _row_velocity
    _row_velocity(f, template, y, amp, amp_norm, sel, peak_ch, fs, upsample,
                  amp_thresh)
    return f


def export_peak_waveform(template, fs, peak_ch, target_fs=30000.0,
                         n=WAVE_EXPORT_N, pre=WAVE_EXPORT_PRE):
    """Peak-channel waveform for plotting: resampled to target_fs, aligned on the trough
    and divided by the trough depth. Returns n samples, NaN-padded."""
    wf = np.asarray(template[:, peak_ch], dtype=float)
    if abs(fs - target_fs) > 1.0:
        m = wf.shape[0]
        t = np.arange(m)
        t_new = np.arange(0, m - 1, fs / target_fs)
        wf = interp1d(t, wf, kind="cubic")(t_new)
    trough = int(np.argmin(wf))
    out = np.full(n, np.nan)
    src0 = trough - pre
    dst0 = 0
    if src0 < 0:
        dst0 = -src0
        src0 = 0
    length = min(n - dst0, wf.shape[0] - src0)
    out[dst0:dst0 + length] = wf[src0:src0 + length]
    depth = abs(np.nanmin(out))
    if depth > 0:
        out = out / depth
    return out


# Depth rows kept above and below the peak channel in export_multichannel
MC_ROWS_HALF = 6
MC_N_ROWS = 2 * MC_ROWS_HALF + 1


def export_multichannel(template, positions, fs, peak_ch, target_fs=30000.0,
                        n=WAVE_EXPORT_N, pre=WAVE_EXPORT_PRE,
                        rows_half=MC_ROWS_HALF):
    """Waveforms by depth row around the peak channel, for plotting.

    Returns an (MC_N_ROWS, n) array; the middle row is the peak depth. Channels at the
    same depth are averaged. Every row uses the peak channel's trough for time alignment
    and is divided by the peak channel's trough depth, so the amplitude decay across
    rows is kept. Rows without a channel are NaN.
    """
    template = np.asarray(template, dtype=float)
    y = positions[:, 1]

    def _resamp(wf):
        if abs(fs - target_fs) > 1.0:
            m = wf.shape[0]; t = np.arange(m)
            t_new = np.arange(0, m - 1, fs / target_fs)
            return interp1d(t, wf, kind="cubic")(t_new)
        return wf

    peak_depth = round(float(y[peak_ch]), 1)
    depths = np.array(sorted({round(float(v), 1) for v in y}))
    # row spacing = median spacing of the probe's depths
    if depths.size > 1:
        pitch = np.median(np.diff(depths))
    else:
        pitch = 20.0
    row_depths = peak_depth + pitch * np.arange(-rows_half, rows_half + 1)

    pk_wf = _resamp(template[:, peak_ch])
    trough = int(np.argmin(pk_wf))
    depth_scale = abs(pk_wf[trough]) or 1.0

    grid = np.full((MC_N_ROWS, n), np.nan)
    for r, rd in enumerate(row_depths):
        chans = np.where(np.isclose(y, rd, atol=pitch / 2.0))[0]
        if chans.size == 0:
            continue
        wf = np.mean([_resamp(template[:, c]) for c in chans], axis=0)
        out = np.full(n, np.nan)
        src0 = trough - pre; dst0 = 0
        if src0 < 0:
            dst0 = -src0; src0 = 0
        length = min(n - dst0, wf.shape[0] - src0)
        out[dst0:dst0 + length] = wf[src0:src0 + length]
        grid[r] = out / depth_scale
    return grid


def extract_features(template, positions, fs, upsample=10, with_waveform=False):
    """All features for one unit. template is (n_samples, n_channels)."""
    template = np.asarray(template, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if template.ndim != 2:
        raise ValueError("template must be 2D (n_samples, n_channels)")
    if positions.shape[0] != template.shape[1]:
        raise ValueError(
            f"positions rows ({positions.shape[0]}) must match channels ({template.shape[1]})"
        )
    peak_ch, ptp = _peak_channel(template)
    feats = {"peak_channel": peak_ch, "n_channels": int(template.shape[1])}
    feats.update(waveform_shape_features(template[:, peak_ch], fs, upsample))
    feats.update(spatial_features(template, positions, fs, peak_ch, ptp, upsample))
    if with_waveform:
        feats["_waveform"] = export_peak_waveform(template, fs, peak_ch)
        feats["_multichannel"] = export_multichannel(template, positions, fs, peak_ch)
    return feats


# Batch extraction and SpikeInterface helpers

def extract_feature_table(templates, positions, fs, unit_ids=None, probe=None,
                          species=None, id_prefix=None, keep_all=True,
                          with_waveforms=False):
    """Features for every unit of one probe, one row per unit.

    Units whose extraction fails are skipped; the count is in df.attrs["extract_fail"].
    With keep_all=False only the id columns and REQUIRED_COLUMNS are kept.
    With with_waveforms=True, returns (df, peak_waveforms, multichannel_waveforms).
    """
    templates = np.asarray(templates, dtype=float)
    positions = np.asarray(positions, dtype=float)
    n = templates.shape[0]
    if unit_ids is None:
        unit_ids = np.arange(n)
    rows, waves, mc, fail = [], [], [], 0
    for u in range(n):
        try:
            f = extract_features(templates[u], positions, fs, with_waveform=with_waveforms)
        except Exception:
            fail += 1
            continue
        if with_waveforms:
            waves.append(f.pop("_waveform")); mc.append(f.pop("_multichannel"))
        uid = int(unit_ids[u])
        f["unit_id"] = uid
        if probe is not None:
            f["probe"] = probe
        if species is not None:
            f["species"] = species
        f["neuron_h5_id"] = (f"{id_prefix}_u{uid}" if id_prefix
                             else (f"{probe}_u{uid}" if probe else f"u{uid}"))
        rows.append(f)
    df = pd.DataFrame(rows)
    if not keep_all:
        ids = [c for c in ["neuron_h5_id", "probe", "unit_id", "species"] if c in df.columns]
        df = df[ids + [c for c in REQUIRED_COLUMNS if c in df.columns]]
    df.attrs["extract_fail"] = fail
    if with_waveforms:
        return df, np.array(waves), np.array(mc)
    return df


# The loaders below read a SpikeInterface export folder. For other formats, write a
# loader that returns the same (templates, positions, fs, unit_ids) tuple.

def resolve_unit_ids(si_dir, n_units, verbose=True):
    """Unit ids in template order, read from (first match wins):
    sorting/numpysorting_info.json, sorting/unit_ids.npy, or else 0..n_units-1
    (with a warning, since those may not be the sorter's ids)."""
    d = Path(si_dir)
    info = d / "sorting/numpysorting_info.json"
    if info.exists():
        ui = json.load(open(info)).get("unit_ids")
        if ui is not None and len(ui) == n_units:
            return np.asarray(ui)
    npy = d / "sorting/unit_ids.npy"
    if npy.exists():
        ui = np.load(npy)
        if len(ui) == n_units:
            return ui
    if verbose:
        print(f"  warning: no unit_ids in {d.name}; using template order 0..{n_units-1} "
              "(may not match the sorter ids)")
    return np.arange(n_units)


def load_si_properties(si_dir):
    """original_cluster_id and KSLabel from sorting/properties/, if present.
    Returns {name: array} in template order."""
    d = Path(si_dir) / "sorting/properties"
    wanted = {"original_cluster_id": "original_cluster_id.npy", "ks_label": "KSLabel.npy"}
    out = {}
    if d.is_dir():
        for name, fn in wanted.items():
            p = d / fn
            if p.exists():
                try:
                    out[name] = np.load(p, allow_pickle=True)
                except Exception:
                    pass
    return out


def load_si_probe(si_dir):
    """Return (templates, positions, fs, unit_ids) from a SpikeInterface export folder."""
    d = Path(si_dir)
    templates = np.load(d / "extensions/templates/average.npy")          # (U, T, C)
    pg = json.load(open(d / "recording_info/probegroup.json"))
    positions = np.asarray(pg["probes"][0]["contact_positions"], dtype=float)  # (C, 2)
    attrs = json.load(open(d / "recording_info/recording_attributes.json"))
    fs = float(attrs["sampling_frequency"])
    unit_ids = resolve_unit_ids(d, templates.shape[0])
    return templates, positions, fs, unit_ids


# find_si_dirs expects this folder layout:
#   {sample}/kilosort/{PREFIX}_{sample}_g0/{sample}_g0_imec{N}[_{ks}]/SI/{dense,sparse}
# The KS suffix (e.g. _KS4_Th=8) may be missing, and PREFIX (catgt, mc, ...) can differ
# between probes of the same sample.

def find_si_dirs(sample_root, ks_tag=None, prefer=("dense", "sparse"), verbose=True):
    """Find the SpikeInterface export folder of each probe in one sample.

    Returns {probe: path}, e.g. {"imec0": .../SI/dense}. If ks_tag is given (e.g.
    "KS4_Th=8"), only probe folders containing it are used. For each probe the first
    variant in `prefer` that exists is chosen.
    """
    root = Path(sample_root)
    ksdir = root / "kilosort"
    if not ksdir.is_dir():
        raise FileNotFoundError(f"no kilosort/ under {root}")

    found = {}   # probe -> list of candidate folders
    for si_variant in ksdir.glob("*_g0/*_imec*/SI/*"):
        if not si_variant.is_dir():
            continue
        probe_dir = si_variant.parent.parent         # {sample}_g0_imec{N}[_{ks}]
        g0 = probe_dir.parent                         # {PREFIX}_{sample}_g0
        m = re.search(r"_imec(\d+)(?:_|$)", probe_dir.name)
        if not m:
            continue
        if ks_tag is not None and ks_tag not in probe_dir.name:
            continue
        ks_name = probe_dir.name[m.end():].lstrip("_")   # text after _imec{N}, may be empty
        found.setdefault(f"imec{m.group(1)}", []).append(dict(
            variant=si_variant.name, path=si_variant,
            prefix=g0.name.split("_g0")[0], ks_name=ks_name or "(none)"))

    def rank(c):
        vp = prefer.index(c["variant"]) if c["variant"] in prefer else len(prefer)
        tag = 0 if (ks_tag and ks_tag in c["ks_name"]) else 1
        return (vp, tag, c["ks_name"])

    chosen = {}
    for probe in sorted(found):
        cands = sorted(found[probe], key=rank)
        best = cands[0]
        chosen[probe] = best["path"]
        if verbose:
            variants = sorted({c["variant"] for c in cands})
            ksset = sorted({c["ks_name"] for c in cands})
            warn = "  (only sparse available)" if best["variant"] == "sparse" else ""
            amb = f"  (several KS runs: {ksset}, using '{best['ks_name']}')" if len(ksset) > 1 else ""
            print(f"  {probe}: {best['variant']:6s} [{best['prefix']}, ks={best['ks_name']}]"
                  f"  (variants={variants}){warn}{amb}\n         {best['path']}")
    if verbose:
        print(f"{len(chosen)} probe(s) in {root.name}: {sorted(chosen)}")
    if not chosen:
        print(f"  nothing matched '*_g0/*_imec*/SI/*' under {ksdir}"
              + (f" with ks_tag '{ks_tag}'" if ks_tag else "") + "; check the path")
    return chosen


def validate_si_dir(si_dir, verbose=True):
    """Check that an export folder has the needed files and that the templates have
    one channel per probe contact (i.e. a dense export). Returns a dict; rep["ok"]
    tells whether the folder can be used."""
    d = Path(si_dir)
    rep = {"si_dir": str(d), "ok": False}
    files = {
        "templates": d / "extensions/templates/average.npy",
        "probegroup": d / "recording_info/probegroup.json",
        "attributes": d / "recording_info/recording_attributes.json",
        "unit_ids": d / "sorting/unit_ids.npy",
    }
    rep["exists"] = {k: v.exists() for k, v in files.items()}
    try:
        import numpy as _np
        t = _np.load(files["templates"], mmap_mode="r")
        rep["templates_shape"] = tuple(t.shape)         # (U, T, C)
        pg = json.load(open(files["probegroup"]))
        n_pos = len(pg["probes"][0]["contact_positions"])
        rep["n_positions"] = n_pos
        rep["channels_match"] = (t.shape[2] == n_pos)
        rep["ok"] = bool(rep["channels_match"] and files["attributes"].exists())
    except Exception as e:
        rep["error"] = repr(e)
    if verbose:
        print(json.dumps(rep, indent=2, default=str))
        if rep.get("channels_match") is False:
            print("  templates are sparse (fewer channels than contacts); a dense export is needed")
    return rep


def extract_si_dirs(dir_by_probe: dict, species=None, id_prefix=None,
                    with_properties=True):
    """Extract features from several probe folders, e.g. {"imec0": path, "imec1": path},
    and concatenate them. With with_properties, original_cluster_id and ks_label are
    added from the sorting properties."""
    frames = []
    for probe, si_dir in dir_by_probe.items():
        templates, positions, fs, unit_ids = load_si_probe(si_dir)
        pre = f"{id_prefix}_{probe}" if id_prefix else probe
        df = extract_feature_table(templates, positions, fs, unit_ids=unit_ids,
                                   probe=probe, species=species, id_prefix=pre)
        if with_properties:
            props = load_si_properties(si_dir)
            if props:
                pf = pd.DataFrame({"unit_id": np.asarray(unit_ids)})
                for k, v in props.items():
                    if len(v) == len(unit_ids):
                        pf[k] = v
                df = df.merge(pf, on="unit_id", how="left")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def process_sample(sample_root, out_csv=None, ks_tag=None, species=None,
                   require_valid=True, verbose=True):
    """Feature table for one sample: find each probe's export folder, keep the usable
    (dense) ones, extract features and optionally write a CSV."""
    root = Path(sample_root)
    sample = root.name
    if verbose:
        print(f"=== {sample} ===")
    dirs = find_si_dirs(root, ks_tag=ks_tag, verbose=verbose)

    good = {}
    for probe, p in dirs.items():
        rep = validate_si_dir(p, verbose=False)
        if rep.get("ok"):
            good[probe] = p
        elif verbose:
            why = rep.get("error") or ("sparse (channels != geometry)"
                                       if rep.get("channels_match") is False else "missing files")
            print(f"  skip {probe}: {why}")
    use = good if (good or require_valid) else dirs
    if require_valid and not good:
        raise RuntimeError(f"{sample}: no usable dense SI dirs (got {sorted(dirs)})")

    df = extract_si_dirs(use, species=species, id_prefix=sample)
    df.insert(0, "sample", sample)
    if out_csv:
        out = Path(out_csv); out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        if verbose:
            print(f"  wrote {out}  ({len(df)} units, probes={sorted(df.probe.unique())})")
    return df
