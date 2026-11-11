"""Grouped nested-CV masked MTL controls on the common feature view.

Both controls use every available endpoint observation and equal task weights.
Missing targets have zero loss; no target or covariate is borrowed from test.
"""
from pathlib import Path
import itertools,json,sys,time
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_compostgate as core
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
OUT=ROOT/'tables/evidence_revision_20260912/mtl_baselines'
OUT.mkdir(parents=True,exist_ok=True)
SEED=20260809

def fit_predict(train,test,features,kind,setting,seed):
    torch.manual_seed(seed)
    pre=core.make_preprocessor(features)
    scaler=StandardScaler()
    x=torch.tensor(scaler.fit_transform(pre.fit_transform(train[features])),dtype=torch.float32)
    q=torch.tensor(scaler.transform(pre.transform(test[features])),dtype=torch.float32)
    means=train.groupby('endpoint').target.mean().reindex(core.ENDPOINT_ORDER).to_numpy()
    sd=train.groupby('endpoint').target.std().reindex(core.ENDPOINT_ORDER).to_numpy()
    sd=np.maximum(sd,1e-6)
    idx=np.array([core.ENDPOINT_ORDER.index(e) for e in train.endpoint])
    y=torch.tensor((train.target.to_numpy()-means[idx])/sd[idx],dtype=torch.float32)
    task=torch.tensor(idx,dtype=torch.long)
    count=np.bincount(idx,minlength=7)
    weight=torch.tensor(1/count[idx]/7,dtype=torch.float32)
    if kind=='Masked shared MLP':
        model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],64),torch.nn.ReLU(),torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Linear(32,7))
    else:
        model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],setting['rank'],bias=False),torch.nn.Linear(setting['rank'],7))
    optimizer=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=setting['decay'])
    row=torch.arange(len(train))
    for epoch in range(setting['epochs']):
        optimizer.zero_grad()
        loss=(((model(x)[row,task]-y)**2)*weight).sum()
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        loss.backward();optimizer.step()
    with torch.no_grad(): prediction=model(q).numpy()*sd+means
    return np.array([prediction[i,core.ENDPOINT_ORDER.index(e)] for i,e in enumerate(test.endpoint)])

obs,common,union=core.load_observations()
obs['observation_id']=np.arange(len(obs))
grid={'Masked shared MLP':[dict(epochs=n,decay=d) for n,d in itertools.product([150,400],[.001,.01])],
      'Masked low-rank linear MTL':[dict(epochs=400,decay=d,rank=r) for r,d in itertools.product([2,4],[.001,.01])]}
(OUT/'settings.json').write_text(json.dumps(dict(seed=SEED,torch=torch.__version__,features=common,grid=grid,inner_folds=3,criterion='mean of seven endpoint MSE values standardized by the corresponding inner-training SD',learning_rate=.003,optimizer='Adam',task_weights='equal',outer_seed=SEED),indent=2),encoding='utf-8')
for fold in range(1,6):
    dest=OUT/f'fold_{fold}_predictions.csv'
    if dest.exists():continue
    t=time.perf_counter()
    train=obs[obs.fold!=fold].copy();test=obs[obs.fold==fold].copy()
    assert set(train.profile_id).isdisjoint(test.profile_id)
    fmap=core.deterministic_fold_map(train.profile_id.to_numpy(),3,SEED+fold*1000+71000)
    train['inner_fold']=train.profile_id.map(fmap)
    train[['observation_id','profile_id','endpoint','inner_fold']].to_csv(OUT/f'fold_{fold}_inner_manifest.csv',index=False)
    predictions=[];search=[]
    for kind,settings in grid.items():
        scores=[]
        for setting in settings:
            errors=[]
            for inner in range(1,4):
                tr=train[train.inner_fold!=inner];va=train[train.inner_fold==inner]
                assert set(tr.profile_id).isdisjoint(va.profile_id)
                pred=fit_predict(tr,va,common,kind,setting,SEED+fold*1000+inner)
                scale=tr.groupby('endpoint').target.std()
                error=pd.DataFrame({'endpoint':va.endpoint,'mse':((va.target-pred)/va.endpoint.map(scale))**2}).groupby('endpoint').mse.mean().mean()
                errors.append(float(error))
            scores.append(np.mean(errors));search.append(dict(outer_fold=fold,model=kind,setting=json.dumps(setting),inner_score=float(np.mean(errors))))
        best=settings[int(np.argmin(scores))]
        pred=fit_predict(train,test,common,kind,best,SEED+fold*1000+900)
        tmp=test[['observation_id','profile_id','endpoint','target']].rename(columns={'target':'y_true'}).copy()
        tmp['y_pred']=pred;tmp['model']=kind;tmp['outer_fold']=fold;tmp['seed']=SEED
        predictions.append(tmp[tmp.endpoint.isin(core.PRIMARY_ENDPOINTS)])
        print(f'MTL fold={fold} model={kind} selected={best} inner_score={min(scores):.4f}',flush=True)
    pd.concat(predictions).to_csv(dest,index=False)
    pd.DataFrame(search).to_csv(OUT/f'fold_{fold}_search.csv',index=False)
    print(f'MTL fold={fold} seconds={time.perf_counter()-t:.1f}',flush=True)
p=pd.concat([pd.read_csv(OUT/f'fold_{f}_predictions.csv') for f in range(1,6)])
p.to_csv(OUT/'oof_predictions.csv',index=False)
result=pd.DataFrame([dict(endpoint=e,model=m,r2=core.safe_r2(g.y_true.to_numpy(),g.y_pred.to_numpy()),rmse=core.rmse(g.y_true,g.y_pred),mae=np.abs(g.y_true-g.y_pred).mean()) for (e,m),g in p.groupby(['endpoint','model'])])
result.to_csv(OUT/'overall_metrics.csv',index=False)
print(result.to_string(index=False),flush=True)
