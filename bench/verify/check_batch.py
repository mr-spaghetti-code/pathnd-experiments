import pandas as pd, openslide
s = pd.read_csv("slides.csv")
rows = []
for r in s.itertuples():
    p = openslide.OpenSlide(r.svs).properties
    d = p.get("aperio.Date", "?")
    rows.append(dict(blind_id=r.blind_id, donor=r.donor, region=r.region_short, stain=r.stain, scanner=p.get("aperio.ScanScope ID", "?"),
                     date=d, ym=("20" + d[-2:] + "-" + d[:2]) if d != "?" else "?", mpp=p.get("aperio.MPP", "?"), mag=p.get("aperio.AppMag", "?")))
m = pd.DataFrame(rows); m.to_csv("verify/scan_meta.csv", index=False)
print(pd.crosstab(m.scanner, m.region).to_string()); print(pd.crosstab(m.mag, m.region).to_string())
print(pd.crosstab(m.ym, m.region).to_string())
m["batch"] = m.scanner + "_" + m.date
print("unique (scanner,date) batches:", m.batch.nunique())
pur = m.groupby("batch").region.agg(lambda x: x.value_counts().iloc[0] / len(x))
print("slides in batches that are region-pure:", int(m.batch.map(pur).eq(1).sum()), "/", len(m))
# within a donor, do different regions get different scan dates?
g = m.groupby("donor").apply(lambda d: d.groupby("region").date.nunique().max())
print("donors where a region's slides share a date with another region's:",
      int(m.groupby("donor").apply(lambda d: d.groupby("date").region.nunique().max() > 1).sum()), "/", m.donor.nunique())
