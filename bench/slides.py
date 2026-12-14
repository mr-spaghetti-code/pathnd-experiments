"""Build bench/slides.csv: one row per available AT/I6 slide with donor-consistent CV folds.

Re-run any time; it rebuilds from the manifests and only includes slides whose .svs exists
(partial downloads, *.part, are ignored).
"""
import hashlib, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())


def md5_fold(donor, k):
    return int(hashlib.md5(donor.encode()).hexdigest(), 16) % k


def main():
    man = pd.concat([pd.read_csv(p) for p in CFG["manifests"]], ignore_index=True)
    man = man[["blind_id", "slide", "donor", "region_short", "stain", "public_s3_uri"]]
    assert not man.blind_id.duplicated().any() and not man.slide.duplicated().any(), "duplicate ids in manifests"
    dropped = (~man.stain.isin(CFG["stains"])).sum()
    man = man[man.stain.isin(CFG["stains"])]
    npers = pd.read_csv(CFG["nonpersonal_csv"], usecols=["slide", "cv_fold"])
    man = man.merge(npers, on="slide", how="left")
    # Decide fold scheme on the FULL manifest so it never flips as slides arrive.
    consistent = man.cv_fold.notna().all() and (man.groupby("donor").cv_fold.nunique() == 1).all()
    if consistent:
        man["cv_fold"] = man.cv_fold.astype(int)
        scheme = "cv_fold from slides_nonpersonal.csv"
    else:
        man["cv_fold"] = [md5_fold(d, CFG["n_folds"]) for d in man.donor]
        scheme = "md5(donor) % 5 (cv_fold missing or not donor-consistent)"
    sd = Path(CFG["slides_dir"])
    man["svs"] = [str(sd / f"{b}.svs") for b in man.blind_id]
    man = man[[Path(p).exists() for p in man.svs]].sort_values("blind_id").reset_index(drop=True)
    man.drop(columns=["slide"]).to_csv(ROOT / "slides.csv", index=False)
    print(f"fold scheme: {scheme}; dropped non-target stains: {dropped}")
    print(f"{len(man)} slides, {man.donor.nunique()} donors")
    print(man.groupby(["region_short", "stain"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    sys.exit(main())
