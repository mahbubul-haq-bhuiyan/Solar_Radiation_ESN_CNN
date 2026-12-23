import pandas as pd, numpy as np, sys
path = "merged_output.csv"  # data file: place merged_output.csv next to this script (see README.md)
usecols = ["Year","Month","Day","Hour","Minute","DHI","DNI","GHI","Clearsky DHI","Clearsky DNI","Clearsky GHI","Dew Point","Temperature","Pressure","Relative Humidity","Solar Zenith Angle","Precipitable Water","Wind Speed","region"]
rows=0
year_counts={}
regions=set()
stats={}
for chunk in pd.read_csv(path, usecols=usecols, chunksize=500000):
    rows+=len(chunk)
    for y,c in chunk["Year"].value_counts().items():
        year_counts[int(y)]=year_counts.get(int(y),0)+int(c)
    regions.update(chunk["region"].dropna().unique().tolist())
    # per-year fingerprints on a sample of chunk: use full chunk aggregates
    chunk["cs_ratio_ghi"] = np.where(chunk["GHI"]>10, chunk["Clearsky GHI"]/chunk["GHI"], np.nan)
    chunk["cs_ratio_dni"] = np.where(chunk["DNI"]>10, chunk["Clearsky DNI"]/chunk["DNI"], np.nan)
    chunk["closure"] = chunk["GHI"] - (chunk["DHI"] + chunk["DNI"]*np.cos(np.radians(chunk["Solar Zenith Angle"])))
    for y, g in chunk.groupby("Year"):
        s = stats.setdefault(int(y), {"n":0,"zen_max":0,"zen_gt90":0,"cs11_ghi":0,"cs11_n":0,"closure_absmean":0.0,"temp_n":0})
        s["n"]+=len(g)
        s["zen_max"]=max(s["zen_max"], float(g["Solar Zenith Angle"].max()))
        s["zen_gt90"]+=int((g["Solar Zenith Angle"]>90).sum())
        valid = g["cs_ratio_ghi"].dropna()
        s["cs11_n"]+=len(valid)
        s["cs11_ghi"]+=int((np.abs(valid-1.1)<0.001).sum())
        s["closure_absmean"]+=float(g["closure"].abs().sum())
print("total rows:", rows)
print("years:", dict(sorted(year_counts.items())))
print("n regions:", len(regions), sorted(regions))
print()
for y in sorted(stats):
    s=stats[y]
    print(f"{y}: n={s['n']:,} zen_max={s['zen_max']:.1f} zen>90 frac={s['zen_gt90']/s['n']:.3f} clearsky/GHI==1.1 frac={s['cs11_ghi']/max(s['cs11_n'],1):.3f} mean|closure|={s['closure_absmean']/s['n']:.2f} W/m2")
