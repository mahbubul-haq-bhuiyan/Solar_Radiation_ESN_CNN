import pandas as pd, numpy as np
path = "merged_output.csv"  # data file: place merged_output.csv next to this script (see README.md)
df = pd.read_csv(path, usecols=["Year","Month","Day","Hour","DHI","DNI","GHI","Clearsky DHI","Clearsky DNI","Clearsky GHI","Dew Point","Temperature","Pressure","Relative Humidity","Solar Zenith Angle","Precipitable Water","Wind Speed","region"])
print("target ranges (2000-2014, physical W/m2):")
for c in ["DHI","DNI","GHI","Clearsky DHI","Clearsky DNI","Clearsky GHI"]:
    print(f"  {c}: min {df[c].min():.1f} max {df[c].max():.1f} mean {df[c].mean():.1f}")
print("feature ranges:")
for c in ["Dew Point","Temperature","Pressure","Relative Humidity","Solar Zenith Angle","Precipitable Water","Wind Speed"]:
    print(f"  {c}: min {df[c].min():.2f} max {df[c].max():.2f} mean {df[c].mean():.2f}")

# Panel score scale-sensitivity check on raw regional means
w = {"DNI":0.45,"DHI":0.08,"GHI":0.18,"Clearsky DNI":0.10,"Clearsky DHI":0.02,"Clearsky GHI":0.03,
     "Solar Zenith Angle":0.05,"Temperature":0.04,"Relative Humidity":0.03,"Precipitable Water":0.015,
     "Dew Point":0.00,"Wind Speed":0.00,"Pressure":0.005}
tot=sum(w.values()); w={k:v/tot for k,v in w.items()}
reg = df.groupby("region")[list(w.keys())].mean()
score_raw = (reg*w).sum(axis=1)
print("\nRAW-feature score (replication): min %.4f max %.4f spread %.4f (%.4f%% of mean)"%(score_raw.min(),score_raw.max(),score_raw.max()-score_raw.min(),100*(score_raw.max()-score_raw.min())/score_raw.mean()))
print("contribution of each feature to mean score:")
contrib = (reg.mean()*pd.Series(w))
print(contrib.sort_values(ascending=False).round(3))
# Consistently scaled score: min-max per feature over regional means
regs = (reg-reg.min())/(reg.max()-reg.min())
score_scaled = (regs*w).sum(axis=1)
print("\nSCALED-feature score: min %.4f max %.4f spread %.4f (%.1f%% of mean)"%(score_scaled.min(),score_scaled.max(),score_scaled.max()-score_scaled.min(),100*(score_scaled.max()-score_scaled.min())/score_scaled.mean()))
print("regions per year-count check: rows per region-year (2000):")
print(df[df.Year==2000].groupby("region").size().describe())
print("regions present 2000-2009:", sorted(df[df.Year<=2009]["region"].unique()))
print("regions added 2010+:", sorted(set(df[df.Year>=2010]["region"].unique())-set(df[df.Year<=2009]["region"].unique())))

# Climatology baseline: fit monthly-hourly means on 2000-2011, test on 2012-2014, physical units
targets=["DHI","DNI","GHI","Clearsky DHI","Clearsky DNI","Clearsky GHI"]
train=df[df.Year<=2011]; test=df[df.Year>=2012]
clim=train.groupby(["region","Month","Hour"])[targets].mean()
test2=test.set_index(["region","Month","Hour"])
pred=clim.reindex(test2.index).values
true=test2[targets].values
err=pred-true
mse=(err**2).mean(axis=0); rmse=np.sqrt(mse); mae=np.abs(err).mean(axis=0)
ss_res=(err**2).sum(axis=0); ss_tot=((true-true.mean(axis=0))**2).sum(axis=0); r2=1-ss_res/ss_tot
print("\nCLIMATOLOGY BASELINE (fit 2000-2011, real held-out test 2012-2014, n=%d, physical W/m2):"%len(test))
for i,c in enumerate(targets):
    print(f"  {c}: RMSE {rmse[i]:7.2f}  MAE {mae[i]:6.2f}  R2 {r2[i]:.4f}")
# Pooled over all 6 targets
print(f"  POOLED: RMSE {np.sqrt((err**2).mean()):.2f} MAE {np.abs(err).mean():.2f} R2 {1-((err**2).sum()/((true-true.mean())**2).sum()):.4f}")
# scaled pooled (min-max per target from TRAIN only, as Algorithm 3 requires)
mn=train[targets].min().values; mx=train[targets].max().values
err_s=(pred-true)/(mx-mn)
print(f"  POOLED SCALED (train-fit scaler): MSE {(err_s**2).mean():.6f} RMSE {np.sqrt((err_s**2).mean()):.4f} MAE {np.abs(err_s).mean():.4f}")
# persistence baseline: previous day same hour (per region), test 2012-2014
# use 24h-lag via shift within region sorted by time
d=df.sort_values(["region","Year","Month","Day","Hour"]).copy()
for c in targets:
    d[c+"_lag24"]=d.groupby("region")[c].shift(24)
t=d[d.Year>=2012].dropna()
errp=t[[c+"_lag24" for c in targets]].values - t[targets].values
print(f"\nPERSISTENCE-24h BASELINE (real held-out 2012-2014, n={len(t)}, physical W/m2): POOLED RMSE {np.sqrt((errp**2).mean()):.2f} MAE {np.abs(errp).mean():.2f} R2 {1-((errp**2).sum()/((t[targets].values-t[targets].values.mean())**2).sum()):.4f}")
for i,c in enumerate(targets):
    print(f"  {c}: RMSE {np.sqrt((errp[:,i]**2).mean()):7.2f}  R2 {1-((errp[:,i]**2).sum()/((t[c].values-t[c].values.mean())**2).sum()):.4f}")
