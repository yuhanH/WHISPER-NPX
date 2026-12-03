"""The `celltype-classify` command (also `python -m celltype_pipeline`).

    celltype-classify --si /path/SAMPLE_g0_imec0_KS4_dense --out preds.csv
    celltype-classify --si dirA dirB --out preds.csv
    celltype-classify --glob "/data/SI/*_KS4_Th=8_dense" --out preds.csv
    celltype-classify --features rec1_features.csv rec2_features.csv --out preds.csv
"""
import argparse
from glob import glob
from pathlib import Path

import pandas as pd

from .matcher import GOOD, MAHA_PCT, classify_features, classify_si_dir, fit_matcher


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="celltype-classify",
        description="Cortical cell-type matching of Neuropixels units to an Allen mouse reference.")
    ap.add_argument("--si", nargs="+", default=[], help="dense SpikeInterface export dir(s)")
    ap.add_argument("--glob", help="glob pattern for SI dirs (quote it)")
    ap.add_argument("--features", nargs="+", default=[],
                    help="feature-table CSV(s), one recording per file "
                         "(output of extract_feature_table)")
    ap.add_argument("--out", default="predictions.csv", help="output CSV path")
    args = ap.parse_args(argv)

    # The model is refit from the bundled reference on every run (a few seconds).

    dirs = list(args.si) + (sorted(glob(args.glob)) if args.glob else [])
    if not dirs and not args.features:
        ap.error("provide --si DIR [DIR ...], --glob PATTERN, or --features CSV [CSV ...]")

    print("fitting classifier on the bundled Allen reference ...")
    model = fit_matcher()
    print(f"reference (somatic): {model.clf.ref_counts_}")
    print(f"OTHER_INH gate radii (pct {MAHA_PCT}): SST={model.maha['SST'].thr:.2f} "
          f"VIP={model.maha['VIP'].thr:.2f}\n")

    out = []
    if dirs:
        print(f"classifying {len(dirs)} SpikeInterface dir(s):")
        out += [p for p in (classify_si_dir(d, model) for d in dirs) if p is not None]
    for f in args.features:
        sample = Path(f).stem
        pred = classify_features(pd.read_csv(f), model, sample=sample)
        ind = pred[pred.in_dist]
        print(f"  {sample:14s} somatic={len(pred):4d} in-dist={len(ind):4d}  "
              f"DA={pred.attrs['harmonization']}({pred.attrs['n_somatic']})  "
              f"{dict(ind.leaf.value_counts())}")
        out.append(pred)
    if not out:
        print("no usable inputs, nothing written")
        return 1

    allp = pd.concat(out, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    allp.to_csv(args.out, index=False)
    ind = allp[allp.in_dist]
    print(f"\nwrote {args.out}  ({len(allp)} somatic units, {len(ind)} in-distribution)")
    print("pooled in-dist leaf %:", (ind.leaf.value_counts(normalize=True) * 100).round(1).to_dict())
    print(f"E/I: E={100 * (ind.ei == 'E').mean():.0f}% I={100 * (ind.ei == 'I').mean():.0f}%  "
          f"confident(match<{GOOD})={100 * (ind.match_dist < GOOD).mean():.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
