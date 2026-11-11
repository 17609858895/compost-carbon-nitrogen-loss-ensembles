from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'tables/evidence_revision_20260912'
metrics=pd.concat([pd.read_csv(p) for p in sorted(OUT.glob('repeat_seed_*/overall_metrics.csv'))],ignore_index=True)
metrics.to_csv(OUT/'repeated_metrics.csv',index=False)
summary=metrics.groupby(['endpoint','model']).agg(seeds=('seed','nunique'),r2_mean=('r2','mean'),r2_sd=('r2','std'),rmse_mean=('rmse','mean'),rmse_sd=('rmse','std'),mae_mean=('mae','mean'),mae_sd=('mae','std')).reset_index()
summary.to_csv(OUT/'repeated_summary.csv',index=False)
base=pd.concat([pd.read_csv(p) for p in sorted((OUT/'repeat_seed_20260809').glob('fold_*_predictions.csv'))])
mtl=OUT/'mtl_baselines/oof_predictions.csv'
if mtl.exists():base=pd.concat([base,pd.read_csv(mtl)],ignore_index=True)
base.to_csv(OUT/'all_base_predictions.csv',index=False)
bm=[]
for (e,m),g in base.groupby(['endpoint','model']):
    err=g.y_true-g.y_pred
    bm.append(dict(endpoint=e,model=m,r2=1-(err**2).sum()/((g.y_true-g.y_true.mean())**2).sum(),rmse=np.sqrt((err**2).mean()),mae=err.abs().mean()))
pd.DataFrame(bm).to_csv(OUT/'all_base_metrics.csv',index=False)
pairs=[('XGBoost-common','XGBoost-augmented matched seed','Additional predictors in XGBoost'),('XGBoost-common','Three-family common equal average','Model families at common view'),('Three-family common equal average','Six-expert equal average','Additional views in equal ensembles'),('Six-expert equal average','Expert ensemble','Learned rather than equal weights'),('Expert ensemble','Independent gated','Independent correction'),('Independent gated','CompostGATE','Graph correction')]
rows=[];cis=[];metriccis=[];fullpairs=[]
for e in ['TC','TN']:
    p=base[base.endpoint==e].pivot(index=['observation_id','profile_id','y_true'],columns='model',values='y_pred').reset_index()
    ids=np.sort(p.profile_id.unique());rng=np.random.default_rng(20260912)
    counts=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=5000)
    take=np.searchsorted(ids,p.profile_id);w=counts[:,take];den=w.sum(axis=1)
    y=p.y_true.to_numpy();ss=w@(y*y)-(w@y)**2/den
    for m in base.model.unique():
        if m not in p:continue
        err=(p.y_true-p[m]).to_numpy()
        r2=1-(w@(err**2))/ss
        lo,hi=np.quantile(r2,[.025,.975]);cis.append(dict(endpoint=e,model=m,metric='r2',ci_low=lo,ci_high=hi))
        for metric,values,estimate in [('R2',r2,1-(err**2).sum()/((y-y.mean())**2).sum()),('RMSE',np.sqrt(w@(err**2)/den),np.sqrt(np.mean(err**2))),('MAE',w@np.abs(err)/den,np.mean(np.abs(err)))]:
            lo,hi=np.quantile(values,[.025,.975]);metriccis.append(dict(endpoint=e,model=m,metric=metric,estimate=estimate,ci_low=lo,ci_high=hi))
    for a in ['XGBoost-common','Expert ensemble','Independent gated','Six-expert equal average']:
        ea=(p.y_true-p[a]).to_numpy();eb=(p.y_true-p['CompostGATE']).to_numpy()
        for metric,diff,estimate in [('RMSE',np.sqrt(w@(ea**2)/den)-np.sqrt(w@(eb**2)/den),np.sqrt(np.mean(ea**2))-np.sqrt(np.mean(eb**2))),('MAE',w@(np.abs(ea)-np.abs(eb))/den,np.mean(np.abs(ea))-np.mean(np.abs(eb)))]:
            lo,hi=np.quantile(diff,[.025,.975]);fullpairs.append(dict(endpoint=e,baseline=a,metric=metric,improvement=estimate,ci_low=lo,ci_high=hi,positive_fraction=(diff>0).mean()))
    def boot(model):return np.sqrt(w@((p.y_true-p[model])**2).to_numpy()/den)
    def point(model):return np.sqrt(np.mean((p.y_true-p[model])**2))
    bootcache={m:boot(m) for m in set(x for pair in pairs for x in pair[:2])}
    for a,b,label in pairs:
        diff=bootcache[a]-bootcache[b];lo,hi=np.quantile(diff,[.025,.975])
        rows.append(dict(endpoint=e,contrast=label,baseline=a,comparison=b,rmse_reduction=point(a)-point(b),ci_low=lo,ci_high=hi,positive_fraction=(diff>0).mean()))
pd.DataFrame(rows).to_csv(OUT/'incremental_paired_bootstrap.csv',index=False)
pd.DataFrame(cis).to_csv(OUT/'base_r2_bootstrap.csv',index=False)
pd.DataFrame(metriccis).to_csv(OUT/'base_metric_bootstrap.csv',index=False)
pd.DataFrame(fullpairs).to_csv(OUT/'full_model_paired_bootstrap.csv',index=False)
rank=[]
for e in ['TC','TN']:
    p=metrics[metrics.endpoint==e].pivot(index='seed',columns='model',values='rmse')
    for a,b,label in pairs:
        if a not in p or b not in p:continue
        diff=p[a]-p[b]
        rank.append(dict(endpoint=e,contrast=label,seeds=len(diff),improvement_mean=diff.mean(),improvement_sd=diff.std(),improved_seeds=int((diff>0).sum())))
pd.DataFrame(rank).to_csv(OUT/'repeated_incremental_summary.csv',index=False)
print(summary[['endpoint','model','seeds','r2_mean','r2_sd','rmse_mean']].to_string(index=False))
