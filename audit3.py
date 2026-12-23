import pandas as pd, numpy as np
rng = np.random.default_rng(42)
path = "merged_output.csv"  # data file: place merged_output.csv next to this script (see README.md)
df = pd.read_csv(path, usecols=["Year","Month","Day","Hour","DHI","DNI","GHI","Clearsky DHI","Clearsky DNI","Clearsky GHI","region"])
targets=["DHI","DNI","GHI","Clearsky DHI","Clearsky DNI","Clearsky GHI"]
# scaler: min/max per target from observed 2000-2014 (train-fit, as Alg.3 requires)
mn=df[targets].min().values; mx=df[targets].max().values; rngv=mx-mn
# Synthetic year 2015 following Algorithm 2 exactly (notebook code)
monthly=df.groupby(["region","Month"])[["GHI","DNI","DHI"]].mean()
hourly=df.groupby(["region","Hour"])[["GHI","DNI","DHI"]].mean()
hmean=hourly.groupby("region")[["GHI","DNI","DHI"]].mean()
clim=df.groupby(["region","Month","Hour"])[targets].mean()  # true monthly-hourly climatology
rows=[]
for (region), g in df.groupby("region"):
    mm=monthly.loc[region]; hm=hourly.loc[region]; hm_mean=hmean.loc[region]
    for month in range(1,13):
        dim=pd.Timestamp(year=2015,month=month,day=1).days_in_month
        for hour in range(24):
            base={}
            for c in ["GHI","DNI","DHI"]:
                base[c]=mm.loc[month,c]*hm.loc[hour,c]/(hm_mean[c]+1e-6)
            n=dim
            noise=rng.normal(1,0.1,size=(n,3))
            vals=np.maximum(0, np.array([base["GHI"],base["DNI"],base["DHI"]])*noise)
            ghi,dni,dhi=vals[:,0],vals[:,1],vals[:,2]
            # climatology prediction for this region/month/hour (same for all days)
            cp=clim.loc[(region,month,hour)].values
            gb=np.array([base["DHI"],base["DNI"],base["GHI"],base["DHI"]*1.1,base["DNI"]*1.1,base["GHI"]*1.1])
            true=np.column_stack([dhi,dni,ghi,ghi*0+dhi*1.1,dni*1.1,ghi*1.1])
            rows.append((true, np.tile(cp,(n,1)), np.tile(gb,(n,1))))
true=np.vstack([r[0] for r in rows]); pred_clim=np.vstack([r[1] for r in rows]); pred_base=np.vstack([r[2] for r in rows])
print(f"synthetic 2015 rows: {len(true):,}")
def report(name, pred):
    err=pred-true
    mse=(err**2).mean(); rmse=np.sqrt(mse); mae=np.abs(err).mean()
    r2=1-((err**2).sum()/((true-true.mean(axis=0))**2).sum())
    errs=(pred-true)/rngv
    print(f"{name}: POOLED physical RMSE {np.sqrt((err**2).mean()):.2f} W/m2, MAE {np.abs(err).mean():.2f} | SCALED MSE {(errs**2).mean():.6f} RMSE {np.sqrt((errs**2).mean()):.4f} MAE {np.abs(errs).mean():.4f} R2 {r2:.4f}")
    for i,c in enumerate(targets):
        print(f"   {c}: RMSE {np.sqrt((err[:,i]**2).mean()):7.2f} R2 {1-((err[:,i]**2).sum()/((true[:,i]-true[:,i].mean())**2).sum()):.4f}")
report("CLIMATOLOGY predictor on synthetic 2015", pred_clim)
report("GENERATOR-BASE predictor on synthetic 2015 (noise floor)", pred_base)
print("\nFor comparison, reported ML results on the synthetic test set (notebook outputs, scaled):")
print("  ESN-CNN: MSE 0.001797 RMSE 0.0424 MAE 0.0251 R2 0.9565")
print("  LSTM:    MSE 0.001233 RMSE 0.0351 MAE 0.0190 R2 0.9699")
print("  DNN:     MSE 0.002931 RMSE 0.0541 MAE 0.0311 R2 0.9293")
print("  ESN:     MSE 0.002483 RMSE 0.0498 MAE 0.0394 R2 0.9401")
# Persistence 24h on real 2012-2014
d=df.sort_values(["region","Year","Month","Day","Hour"]).copy()
for c in targets:
    d[c+"_lag"]=d.groupby("region")[c].shift(24)
t=d[d.Year>=2012].dropna()
errp=t[[c+"_lag" for c in targets]].values - t[targets].values
truep=t[targets].values
errps=errp/rngv
print(f"\nPERSISTENCE-24h on real 2012-2014 (n={len(t):,}): POOLED physical RMSE {np.sqrt((errp**2).mean()):.2f} MAE {np.abs(errp).mean():.2f} R2 {1-((errp**2).sum()/((truep-truep.mean(axis=0))**2).sum()):.4f} | SCALED MSE {(errps**2).mean():.6f} RMSE {np.sqrt((errps**2).mean()):.4f} MAE {np.abs(errps).mean():.4f}")
for i,c in enumerate(targets):
    print(f"   {c}: RMSE {np.sqrt((errp[:,i]**2).mean()):7.2f} R2 {1-((errp[:,i]**2).sum()/((truep[:,i]-truep[:,i].mean())**2).sum()):.4f}")
