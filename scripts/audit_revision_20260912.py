"""Read-only data checks for the requested evidence revision."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'tables/evidence_revision_20260912'
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'scripts'))
from audit_and_screen_features import load_tables, build_observations

tables, paths, common=load_tables()
rebuilt,_,_,_=build_observations(tables,common)
obs=pd.read_csv(ROOT/'data/processed/heterogeneous_observations.csv')
assert len(obs)==len(rebuilt)==2114
assert obs.profile_id.nunique()==1251
for e in tables:
    a=obs[obs.endpoint==e].sort_values(['profile_id','target'])
    b=rebuilt[rebuilt.endpoint==e].sort_values(['profile_id','target'])
    assert np.allclose(a.target,b.target)
    assert np.array_equal(a.profile_id,b.profile_id)
p=obs.pivot_table(index='profile_id',columns='endpoint',values='target',aggfunc='median')
presence=p.notna()
pattern=presence.apply(lambda r:' + '.join(r.index[r]),axis=1)
patterns=pattern.value_counts().rename_axis('endpoints').reset_index(name='configurations')
patterns['endpoint_count']=patterns.endpoints.str.count(' \\+ ')+1
patterns.to_csv(OUT/'endpoint_patterns.csv',index=False)
summary={'observations':len(obs),'configurations':len(p),'endpoint_count_distribution':presence.sum(axis=1).value_counts().sort_index().to_dict(),'single_endpoint_percent':float(100*(presence.sum(axis=1)==1).mean()),'complete_configurations':int(presence.all(axis=1).sum()),'raw_target_columns':{e:str(t.columns[-1]) for e,t in tables.items()},'raw_sha256':{e:hashlib.sha256(path.read_bytes()).hexdigest() for e,path in paths.items()}}
balance=[]; rows=[]
for label,total,gases in [('carbon','TC',['CO2','CH4']),('nitrogen','TN',['NH3','N2O'])]:
    q=p[[total,*gases]].dropna().copy()
    q['gas_sum']=q[gases].sum(axis=1)
    q['excess_pp']=q.gas_sum-q[total]
    q['element']=label
    q['total_endpoint']=total
    q['total_loss']=q[total]
    rows.append(q.reset_index())
    balance.append({'element':label,'n_configurations':len(q),'median_excess_pp':float(q.excess_pp.median()),'maximum_excess_pp':float(q.excess_pp.max()),**{f'violations_gt_{tol:g}_pp':int((q.excess_pp>tol+1e-9).sum()) for tol in [0,.5,1,5]}})
pd.concat(rows,ignore_index=True).to_csv(OUT/'mass_balance_rows.csv',index=False)
pd.DataFrame(balance).to_csv(OUT/'mass_balance_summary.csv',index=False)
summary['mass_balance']=balance
summary['balance_interpretation']='Necessary consistency check conditional on common initial-element denominators and measurement periods; neither violations nor passes uniquely identify study linkage.'
g=pd.read_csv(ROOT/'tables/revision_20260905/compostgate_transfer_gates.csv')
summary['tc_independent_gates']=g[(g.endpoint=='TC')&(g.calibrator=='Independent')].gate.tolist()
summary['scale_screen_seed_rule']='20260809 + fold'
summary['main_xgb_seed_rule']='20260809 + 1000 * fold + 900'
(OUT/'initial_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
print(patterns[patterns.endpoint_count>=5].to_string(index=False))
