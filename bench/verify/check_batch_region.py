"""Is region accuracy explainable by scan batch? (1) scan-date-only predictor under the same donor folds;
(2) encoder OOF balanced accuracy on slides scanned in months that contain >=2 regions in the dataset."""
import glob, json
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bac
from sklearn.neighbors import KNeighborsClassifier
m = pd.read_csv("verify/scan_meta.csv")
s = pd.read_csv("slides.csv").merge(m[["blind_id", "date", "ym", "scanner"]], on="blind_id")
s["days"] = pd.to_datetime(s.date, format="%m/%d/%y").map(pd.Timestamp.toordinal)
y, f = s.region_short.values, s.cv_fold.values
for k in (1, 5, 15):
    pred = np.empty(len(s), object)
    for fo in np.unique(f):
        tr = f != fo
        pred[~tr] = KNeighborsClassifier(k).fit(s.days.values[tr, None], y[tr]).predict(s.days.values[~tr, None])
    print(f"scan-date-only kNN(k={k}) region4 balanced acc (donor folds): {bac(y, pred):.3f}")
# also stain-wise
mixed_months = s.groupby("ym").region_short.nunique()
s["mixed"] = s.ym.map(mixed_months) >= 2
print("slides in mixed-region months:", int(s.mixed.sum()), "regions:", s[s.mixed].region_short.value_counts().to_dict())
cache = sorted(glob.glob("results/cache/region4_pooled__*__ca0064fa98.json"))
for p in cache:
    r = json.load(open(p)); o = pd.DataFrame(r["oof"]).merge(s[["blind_id", "mixed"]], on="blind_id")
    a_all = bac(o.y, o.pred); a_mx = bac(o.y[o.mixed], o.pred[o.mixed]); a_pure = bac(o.y[~o.mixed], o.pred[~o.mixed])
    acc_mx = (o.y[o.mixed] == o.pred[o.mixed]).mean()
    print(f"{r['encoder']:10s} all {a_all:.3f}  mixed-month bacc {a_mx:.3f} (acc {acc_mx:.3f}, n={o.mixed.sum()})  pure-month bacc {a_pure:.3f}")
# stricter: same exact scan day contains >=2 regions; and date-only kNN(1) on the strata
pred1 = np.empty(len(s), object)
for fo in np.unique(f):
    tr = f != fo
    pred1[~tr] = KNeighborsClassifier(1).fit(s.days.values[tr, None], y[tr]).predict(s.days.values[~tr, None])
s["date1"] = pred1
s["mixday"] = s.date.map(s.groupby("date").region_short.nunique()) >= 2
print("date-only kNN1 on mixed-month:", round(bac(y[s.mixed], pred1[s.mixed]), 3), " on mixed-day:", round(bac(y[s.mixday], pred1[s.mixday]), 3))
print("slides on mixed-region days:", int(s.mixday.sum()), s[s.mixday].region_short.value_counts().to_dict())
for p in cache:
    r = json.load(open(p)); o = pd.DataFrame(r["oof"]).merge(s[["blind_id", "mixday"]], on="blind_id")
    print(f"{r['encoder']:10s} mixed-day bacc {bac(o.y[o.mixday], o.pred[o.mixday]):.3f}")
