"""Repeated grouped CV, matched expert controls and held-out split conformal.

The historical implementation and data remain unchanged. The sole alteration
to its expert fitting function exposes all six already-computed predictions.
Seeds change outer partitions, inner partitions and stochastic model fits.
Conformal calibration configurations are removed from every fitting stage.
"""
from pathlib import Path
import argparse, hashlib, inspect, json, math, platform, sys, time
import numpy as np
import pandas as pd
import sklearn, scipy, xgboost, lightgbm

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_compostgate as core

OUT=ROOT/'tables/evidence_revision_20260912'
OUT.mkdir(parents=True,exist_ok=True)
BASE_SEED=20260809
source=inspect.getsource(core.fit_endpoint_experts)
assert source.count('candidate_test_predictions[:, xgb_common_index]')==1
source=source.replace('candidate_test_predictions[:, xgb_common_index]','candidate_test_predictions')
namespace=core.__dict__.copy()
exec(compile(source,'<expose_existing_expert_predictions>','exec'),namespace)
fit_experts=namespace['fit_endpoint_experts']

def metrics(frame):
    return pd.DataFrame([dict(endpoint=e,model=m,n=len(g),r2=core.safe_r2(g.y_true.to_numpy(),g.y_pred.to_numpy()),rmse=core.rmse(g.y_true,g.y_pred),mae=float(np.abs(g.y_true-g.y_pred).mean())) for (e,m),g in frame.groupby(['endpoint','model'],sort=False)])

def fit_partition(train,query,common,union,fold,seed,extra_controls=False,complete_ids=None):
    core.SEED=seed
    namespace['SEED']=seed
    train=train.reset_index(drop=True)
    query=query.reset_index(drop=True)
    assert set(train.profile_id).isdisjoint(query.profile_id)
    tr=np.zeros((len(train),7));te=np.zeros((len(query),7))
    candidates={};weights=[];gates=[]
    means=np.zeros(7);scales=np.zeros(7)
    for i,e in enumerate(core.ENDPOINT_ORDER):
        own=train[train.endpoint==e]
        means[i]=own.target.mean();scales[i]=max(own.target.std(ddof=1),1e-12)
        tr[:,i],te[:,i],_,wr,candidate=fit_experts(e,fold,train,query,common,union)
        candidates[e]=candidate
        weights.extend(wr)
    adjacency,overlap=core.learn_task_graph(train,tr,means,scales)
    tz=core.standardized_context(tr,means,scales)
    qz=core.standardized_context(te,means,scales)
    prediction_rows=[]
    for e in core.PRIMARY_ENDPOINTS:
        i=core.ENDPOINT_ORDER.index(e)
        tm=train.endpoint.to_numpy()==e;qm=query.endpoint.to_numpy()==e
        own=train.loc[tm].reset_index(drop=True);test=query.loc[qm].reset_index(drop=True)
        ip,itr,ig,ibr,igr,iname=core.fit_gated_calibrator(e,fold,own,test,tr[tm,i],te[qm,i],tz[tm],qz[qm],adjacency,scales[i],graph=False)
        gp,_,gg,gbr,ggr,gname=core.fit_gated_calibrator(e,fold,own,test,itr,ip,tz[tm],qz[qm],adjacency,scales[i],graph=True)
        for label,gate,br,gr,name in [('Independent',ig,ibr,igr,iname),('TaskGraph',gg,gbr,ggr,gname)]:
            gates.append(dict(outer_fold=fold,endpoint=e,calibrator=label,gate=gate,meta_train_base_rmse=br,meta_train_gated_rmse=gr,selected_residual_model=name))
        cp=candidates[e][qm]
        predictions={'XGBoost-common':cp[:,0], 'Six-expert equal average':cp.mean(axis=1),'Expert ensemble':te[qm,i],'Independent gated':ip,'CompostGATE':gp}
        if extra_controls:
            features=core.endpoint_features(own,common,union,core.Candidate('XGBoost','heterogeneous'))
            if set(features)==set(common):
                predictions['XGBoost-augmented matched seed']=cp[:,0]
            else:
                model=core.Candidate('XGBoost','heterogeneous').make(features,seed=seed+fold*1000+900)
                model.fit(own[features],own.target)
                predictions['XGBoost-augmented matched seed']=model.predict(test[features])
            predictions['Three-family common equal average']=cp[:,[0,2,4]].mean(axis=1)
            predictions['Three-family augmented equal average']=cp[:,[1,3,5]].mean(axis=1)
        if complete_ids is not None:
            complete=own[own.profile_id.isin(complete_ids)]
            model=core.Candidate('XGBoost','common').make(common,seed=seed+fold*1000+900)
            model.fit(complete[common],complete.target)
            predictions['Complete-case XGBoost-common']=model.predict(test[common])
        for name,values in predictions.items():
            for row,value in zip(test.itertuples(index=False),values):
                prediction_rows.append(dict(seed=seed,outer_fold=fold,endpoint=e,model=name,observation_id=int(row.observation_id),profile_id=int(row.profile_id),role=row.role,y_true=float(row.target),y_pred=float(value)))
    return pd.DataFrame(prediction_rows),pd.DataFrame(weights),pd.DataFrame(gates)

def repeat(seed):
    folder=OUT/f'repeat_seed_{seed}'
    folder.mkdir(exist_ok=True)
    obs,common,union=core.load_observations()
    obs['observation_id']=np.arange(len(obs))
    fmap=core.deterministic_fold_map(obs.profile_id.to_numpy(),5,seed)
    if seed==BASE_SEED:
        assert np.array_equal(obs.fold,obs.profile_id.map(fmap))
    obs['fold']=obs.profile_id.map(fmap)
    obs['role']='test'
    obs[['observation_id','profile_id','endpoint','fold']].to_csv(folder/'fold_manifest.csv',index=False)
    complete=obs.groupby('profile_id').endpoint.nunique()
    complete_ids=set(complete[complete==7].index)
    started=time.perf_counter()
    for fold in range(1,6):
        target=folder/f'fold_{fold}_predictions.csv'
        if target.exists():
            continue
        t=time.perf_counter()
        pred,weights,gates=fit_partition(obs[obs.fold!=fold],obs[obs.fold==fold],common,union,fold,seed,extra_controls=True,complete_ids=complete_ids if seed==BASE_SEED else None)
        pred.to_csv(target,index=False)
        weights.to_csv(folder/f'fold_{fold}_weights.csv',index=False)
        gates.to_csv(folder/f'fold_{fold}_gates.csv',index=False)
        print(f'repeat seed={seed} fold={fold} seconds={time.perf_counter()-t:.1f}',flush=True)
    predictions=pd.concat([pd.read_csv(folder/f'fold_{fold}_predictions.csv') for fold in range(1,6)],ignore_index=True)
    result=metrics(predictions);result.insert(0,'seed',seed)
    result.to_csv(folder/'overall_metrics.csv',index=False)
    if seed==BASE_SEED:
        old=pd.read_csv(ROOT/'tables/revision_20260905/compostgate_oof_predictions.csv')
        new=predictions[predictions.model.isin(old.model.unique())]
        keys=['outer_fold','endpoint','model','profile_id','y_true']
        old=old.sort_values(keys+['y_pred']).reset_index(drop=True)
        new=new.sort_values(keys+['y_pred']).reset_index(drop=True)
        assert old[keys].equals(new[keys])
        maximum=float(np.max(np.abs(old.y_pred-new.y_pred)))
        # Refit differs only at floating-point precision (up to 3.2e-6 pp).
        tolerance=1e-5
        (folder/'historical_reproduction.json').write_text(json.dumps({'maximum_absolute_prediction_difference':maximum,'tolerance':tolerance,'matched':maximum<tolerance},indent=2),encoding='utf-8')
        assert maximum<tolerance,maximum
    (folder/'complete.json').write_text(json.dumps({'seed':seed,'seconds_this_invocation':time.perf_counter()-started,'outer_folds':5,'partition_and_fit_seed_varied':True},indent=2),encoding='utf-8')
    print(result.to_string(index=False),flush=True)

def conformal():
    seed=BASE_SEED
    folder=OUT/'split_conformal'
    folder.mkdir(exist_ok=True)
    obs,common,union=core.load_observations()
    obs['observation_id']=np.arange(len(obs))
    for fold in range(1,6):
        target=folder/f'fold_{fold}_intervals.csv'
        if target.exists():
            continue
        t=time.perf_counter()
        outer_train=obs[obs.fold!=fold].copy();outer_test=obs[obs.fold==fold].copy()
        ids=np.array(sorted(outer_train.profile_id.unique()))
        rng=np.random.default_rng(seed+50000+fold)
        calibration_ids=set(rng.permutation(ids)[:math.ceil(.2*len(ids))])
        calibration=outer_train[outer_train.profile_id.isin(calibration_ids)].copy()
        proper=outer_train[~outer_train.profile_id.isin(calibration_ids)].copy()
        proper['role']='proper_train';calibration['role']='calibration';outer_test['role']='test'
        assert set(proper.profile_id).isdisjoint(calibration.profile_id)
        assert set(outer_train.profile_id).isdisjoint(outer_test.profile_id)
        manifest=pd.concat([proper,calibration,outer_test])[['observation_id','profile_id','endpoint','role']]
        assert len(manifest)==2114 and not manifest.duplicated('observation_id').any()
        assert manifest.groupby('profile_id').role.nunique().max()==1
        manifest.to_csv(folder/f'fold_{fold}_split_manifest.csv',index=False)
        queries=pd.concat([calibration,outer_test],ignore_index=True)
        pred,weights,gates=fit_partition(proper,queries,common,union,fold,seed)
        pred.to_csv(folder/f'fold_{fold}_predictions.csv',index=False)
        weights.to_csv(folder/f'fold_{fold}_weights.csv',index=False)
        gates.to_csv(folder/f'fold_{fold}_gates.csv',index=False)
        intervals=[];quantiles=[];scores=[]
        for e in core.PRIMARY_ENDPOINTS:
            for model in ['Expert ensemble','CompostGATE']:
                cal=pred[(pred.endpoint==e)&(pred.model==model)&(pred.role=='calibration')].copy()
                cal['score']=np.abs(cal.y_true-cal.y_pred)
                grouped=cal.groupby('profile_id').score.max()
                assert len(grouped)>=19,(fold,e,len(grouped))
                for pid,value in grouped.items():
                    scores.append(dict(outer_fold=fold,endpoint=e,model=model,profile_id=int(pid),score=float(value)))
                test=pred[(pred.endpoint==e)&(pred.model==model)&(pred.role=='test')].copy()
                for level in [.8,.95]:
                    k=math.ceil((len(grouped)+1)*level)
                    q=float(np.sort(grouped.to_numpy())[k-1]) if k<=len(grouped) else float('inf')
                    quantiles.append(dict(outer_fold=fold,endpoint=e,model=model,level=level,calibration_configurations=len(grouped),order_statistic=k,half_width_pp=q,proper_train_observations=int((proper.endpoint==e).sum())))
                    tmp=test.copy();tmp['level']=level;tmp['half_width_pp']=q
                    tmp['lower']=tmp.y_pred-q;tmp['upper']=tmp.y_pred+q
                    tmp['covered']=(tmp.y_true>=tmp.lower)&(tmp.y_true<=tmp.upper)
                    intervals.append(tmp)
        pd.concat(intervals,ignore_index=True).to_csv(target,index=False)
        pd.DataFrame(quantiles).to_csv(folder/f'fold_{fold}_quantiles.csv',index=False)
        pd.DataFrame(scores).to_csv(folder/f'fold_{fold}_scores.csv',index=False)
        print(f'conformal fold={fold} seconds={time.perf_counter()-t:.1f}',flush=True)
    intervals=pd.concat([pd.read_csv(folder/f'fold_{f}_intervals.csv') for f in range(1,6)],ignore_index=True)
    intervals.to_csv(folder/'intervals.csv',index=False)
    rows=[]
    for (e,m,level),g in intervals.groupby(['endpoint','model','level']):
        group_coverage=g.groupby('profile_id').covered.all()
        rows.append(dict(endpoint=e,model=m,level=level,observations=len(g),configurations=len(group_coverage),row_coverage=g.covered.mean(),configuration_coverage=group_coverage.mean(),mean_width_pp=2*g.half_width_pp.mean(),r2=core.safe_r2(g.y_true.to_numpy(),g.y_pred.to_numpy()),rmse=core.rmse(g.y_true,g.y_pred)))
    pd.DataFrame(rows).to_csv(folder/'coverage_summary.csv',index=False)
    (folder/'complete.json').write_text(json.dumps({'calibration_fraction_of_outer_training_configurations':.2,'calibration_score':'maximum absolute residual within each endpoint configuration','calibration_order_statistic':'ceil((m+1)*level)','all_fitting_stages_exclude_calibration_and_test':True,'coverage_target':'all endpoint observations in a new exchangeable configuration; no study-level guarantee'},indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['repeat','conformal'],required=True)
    parser.add_argument('--seeds',type=int,nargs='*',default=[BASE_SEED])
    args=parser.parse_args()
    env={m.__name__:m.__version__ for m in [np,pd,sklearn,scipy,xgboost,lightgbm]}
    env.update(python=platform.python_version(),implementation_sha256=hashlib.sha256((ROOT/'scripts/run_compostgate.py').read_bytes()).hexdigest(),runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'runtime.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    if args.mode=='repeat':
        for seed in args.seeds:repeat(seed)
    else:conformal()
