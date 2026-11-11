"""Summaries for the Bioresource Technology revision (25 October 2026).

Reads cached ten-seed predictions and the outputs of revision_bt_20261025.py.
Paired contrasts use complete-configuration cluster bootstrap within each seed;
pooled percentile intervals mix the ten seeds so that partition, fitting and
configuration-sampling variability are all represented.
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'tables/evidence_revision_20260912'
OUT = ROOT / 'tables/revision_bt_20261025'
SEEDS = list(range(20260809, 20260819))
B = 2000
STAGES = [
    ('XGBoost-common', 'Common-view XGBoost'),
    ('XGBoost-augmented matched seed', 'Augmented-view XGBoost'),
    ('Three-family common equal average', 'Three families, common view (equal)'),
    ('Six-expert equal average', 'Six experts, two views (equal)'),
    ('Expert ensemble', 'Learned expert weights'),
    ('Independent gated', 'Independent residual correction'),
    ('CompostGATE', 'Graph residual correction (full pipeline)'),
]
CONTRASTS = [
    ('Additional predictors (feature view)', 'XGBoost-common', 'XGBoost-augmented matched seed'),
    ('Model-family diversity', 'XGBoost-common', 'Three-family common equal average'),
    ('Second feature view in equal ensemble', 'Three-family common equal average', 'Six-expert equal average'),
    ('Learned rather than equal weights', 'Six-expert equal average', 'Expert ensemble'),
    ('Independent residual correction', 'Expert ensemble', 'Independent gated'),
    ('Graph residual correction', 'Independent gated', 'CompostGATE'),
    ('Full pipeline vs six-expert equal average', 'Six-expert equal average', 'CompostGATE'),
    ('Full pipeline vs common-view XGBoost', 'XGBoost-common', 'CompostGATE'),
]


def cached_predictions():
    frames = [pd.read_csv(CACHE / f'repeat_seed_{s}' / f'fold_{f}_predictions.csv') for s in SEEDS for f in range(1, 6)]
    return pd.concat(frames, ignore_index=True)


def cluster_parts(frame, model):
    g = frame[frame.model == model].sort_values('observation_id')
    err = (g.y_true - g.y_pred) ** 2
    parts = pd.DataFrame({'profile_id': g.profile_id, 'sse': err, 'n': 1, 'sy': g.y_true, 'syy': g.y_true ** 2,
                          'sae': np.abs(g.y_true - g.y_pred)})
    return parts.groupby('profile_id').sum().sort_index()


def boot_metrics(parts, counts):
    n = counts @ parts.n.to_numpy(); sse = counts @ parts.sse.to_numpy()
    sy = counts @ parts.sy.to_numpy(); syy = counts @ parts.syy.to_numpy()
    rmse = np.sqrt(sse / n); r2 = 1 - sse / (syy - sy ** 2 / n)
    return rmse, r2


def paired_ten_seed(predictions):
    rows, stage_rows, draws = [], [], {}
    for endpoint in ['TC', 'TN']:
        for seed in SEEDS:
            frame = predictions[(predictions.seed == seed) & (predictions.endpoint == endpoint)]
            parts = {m: cluster_parts(frame, m) for m, _ in STAGES}
            ids = parts['CompostGATE'].index
            assert all(p.index.equals(ids) for p in parts.values())
            rng = np.random.default_rng(seed + 777)
            counts = rng.multinomial(len(ids), np.repeat(1 / len(ids), len(ids)), size=B)
            point = {m: boot_metrics(p, np.ones((1, len(ids)))) for m, p in parts.items()}
            boot = {m: boot_metrics(p, counts) for m, p in parts.items()}
            for m, label in STAGES:
                stage_rows.append(dict(endpoint=endpoint, seed=seed, model=m, label=label,
                                       rmse=float(point[m][0][0]), r2=float(point[m][1][0])))
                draws.setdefault((endpoint, 'stage', m), []).append(boot[m][1])
            for label, base, new in CONTRASTS:
                d_rmse = point[base][0][0] - point[new][0][0]
                d_r2 = point[new][1][0] - point[base][1][0]
                rows.append(dict(endpoint=endpoint, seed=seed, contrast=label, baseline=base, comparator=new,
                                 rmse_reduction=float(d_rmse), r2_gain=float(d_r2)))
                draws.setdefault((endpoint, 'contrast', label), []).append(boot[base][0] - boot[new][0])
    per_seed = pd.DataFrame(rows); stages = pd.DataFrame(stage_rows)
    summary = []
    for (endpoint, label), g in per_seed.groupby(['endpoint', 'contrast'], sort=False):
        pooled = np.concatenate(draws[(endpoint, 'contrast', label)])
        summary.append(dict(endpoint=endpoint, contrast=label,
                            mean_rmse_reduction=g.rmse_reduction.mean(), sd_rmse_reduction=g.rmse_reduction.std(ddof=1),
                            min_rmse_reduction=g.rmse_reduction.min(), max_rmse_reduction=g.rmse_reduction.max(),
                            mean_r2_gain=g.r2_gain.mean(),
                            seeds_favouring_comparator=int((g.rmse_reduction > 0).sum()),
                            seeds_favouring_baseline=int((g.rmse_reduction < 0).sum()),
                            pooled_p2_5=float(np.percentile(pooled, 2.5)), pooled_p97_5=float(np.percentile(pooled, 97.5)),
                            pooled_fraction_favouring_comparator=float((pooled > 0).mean())))
    stage_summary = []
    for (endpoint, m), g in stages.groupby(['endpoint', 'model'], sort=False):
        pooled = np.concatenate(draws[(endpoint, 'stage', m)])
        stage_summary.append(dict(endpoint=endpoint, model=m, label=g.label.iloc[0], r2_mean=g.r2.mean(), r2_sd=g.r2.std(ddof=1),
                                  r2_min=g.r2.min(), r2_max=g.r2.max(), rmse_mean=g.rmse.mean(), rmse_sd=g.rmse.std(ddof=1),
                                  r2_pooled_p2_5=float(np.percentile(pooled, 2.5)), r2_pooled_p97_5=float(np.percentile(pooled, 97.5))))
    return per_seed, pd.DataFrame(summary), stages, pd.DataFrame(stage_summary)


sys.path.insert(0, str(ROOT / 'scripts'))
import run_compostgate as core  # noqa: E402


def r2(g):
    return core.safe_r2(g.y_true.to_numpy(), g.y_pred.to_numpy())


def msd(values):
    values = np.asarray(list(values), dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else float('nan')


def thresholds_summary():
    rows, gains, preds = [], [], []
    for seed in SEEDS:
        folder = OUT / 'thresholds' / f'seed_{seed}'
        gains.append(pd.concat([pd.read_csv(folder / f'fold_{f}_gates.csv') for f in range(1, 6)]))
        preds.append(pd.concat([pd.read_csv(folder / f'fold_{f}_predictions.csv') for f in range(1, 6)]))
    gains = pd.concat(gains); preds = pd.concat(preds)
    # Best raw inner gain per seed, fold, endpoint and stage at the reference threshold.
    ref = gains[gains.threshold == 0.0025]
    best = ref.groupby(['seed', 'outer_fold', 'endpoint', 'calibrator']).relative_gain.max().reset_index()
    dist = []
    for (e, c), g in best.groupby(['endpoint', 'calibrator']):
        v = 100 * g.relative_gain
        dist.append(dict(endpoint=e, stage=c, n=len(v), median_pct=v.median(), q25_pct=v.quantile(.25), q75_pct=v.quantile(.75),
                         max_pct=v.max(), open_at_0_25=int((v >= .25).sum()), within_0_1_of_cutoff=int(((v >= .15) & (v < .35)).sum())))
    for (t, e, m), g in preds[preds.model.isin(['Independent gated', 'CompostGATE'])].groupby(['threshold', 'endpoint', 'model']):
        per = [r2(h) for _, h in g.groupby('seed')]
        rmse = [core.rmse(h.y_true, h.y_pred) for _, h in g.groupby('seed')]
        opened = gains[(gains.threshold == t) & (gains.endpoint == e) & (gains.calibrator == ('Independent' if m == 'Independent gated' else 'TaskGraph'))] \
            .drop_duplicates(['seed', 'outer_fold']).applied_gate.gt(0).mean()
        rows.append(dict(threshold_pct=100 * t, endpoint=e, model=m, r2_mean=np.mean(per), r2_sd=np.std(per, ddof=1),
                         rmse_mean=np.mean(rmse), rmse_sd=np.std(rmse, ddof=1), fraction_gates_open=opened))
    return pd.DataFrame(dist), pd.DataFrame(rows)


def graph_summary():
    g = pd.concat([pd.read_csv(OUT / 'thresholds' / f'seed_{s}' / f'fold_{f}_graph.csv') for s in SEEDS for f in range(1, 6)])
    g = g[g.weight != 0]
    out = g.groupby(['source', 'target']).agg(n=('weight', 'size'), mean_edge=('weight', 'mean'), sd=('weight', 'std'),
                                              minimum=('weight', 'min'), maximum=('weight', 'max'),
                                              positive_fraction=('weight', lambda v: (v > 0).mean()),
                                              mean_overlap=('overlap', 'mean')).reset_index()
    out['sign_consistency'] = np.maximum(out.positive_fraction, 1 - out.positive_fraction)
    return out.sort_values('mean_edge', key=np.abs, ascending=False)


def system_summary(predictions):
    rows, folds = [], []
    for seed in SEEDS:
        folder = OUT / 'system_blocked' / f'seed_{seed}'
        p = pd.concat([pd.read_csv(folder / f'fold_{f}_predictions.csv') for f in range(1, 6)])
        for (e, m), g in p.groupby(['endpoint', 'model']):
            rows.append(dict(seed=seed, endpoint=e, model=m, design='Process-system-blocked', r2=r2(g),
                             rmse=core.rmse(g.y_true, g.y_pred), mae=float(np.abs(g.y_true - g.y_pred).mean())))
        for (e, f), g in p[p.model == 'CompostGATE'].groupby(['endpoint', 'outer_fold']):
            folds.append(dict(seed=seed, endpoint=e, outer_fold=f, n=len(g), r2=r2(g)))
        c = predictions[(predictions.seed == seed) & predictions.model.isin(p.model.unique())]
        for (e, m), g in c.groupby(['endpoint', 'model']):
            rows.append(dict(seed=seed, endpoint=e, model=m, design='Configuration-blocked', r2=r2(g),
                             rmse=core.rmse(g.y_true, g.y_pred), mae=float(np.abs(g.y_true - g.y_pred).mean())))
    per = pd.DataFrame(rows)
    summary = per.groupby(['design', 'endpoint', 'model']).agg(r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'),
                                                               rmse_mean=('rmse', 'mean'), rmse_sd=('rmse', 'std'),
                                                               mae_mean=('mae', 'mean')).reset_index()
    manifest = pd.read_csv(OUT / 'system_blocked' / f'seed_{BASE}' / 'fold_manifest.csv')
    sizes = manifest.drop_duplicates('profile_id').groupby('system_id').size()
    meta = dict(systems=int(sizes.size), singleton_systems=int((sizes == 1).sum()), largest_system=int(sizes.max()),
                median_system=float(sizes.median()))
    return per, summary, pd.DataFrame(folds), meta, manifest[['profile_id', 'system_id']].drop_duplicates()


def seen_system_summary(predictions, systems):
    rows = []
    for seed in SEEDS:
        man = pd.read_csv(CACHE / f'repeat_seed_{seed}' / 'fold_manifest.csv').merge(systems, on='profile_id')
        p = predictions[predictions.seed == seed]
        for f in range(1, 6):
            train_systems = set(man[man.fold != f].system_id)
            seen = set(man[(man.fold == f) & man.system_id.isin(train_systems)].profile_id)
            q = p[p.outer_fold == f].assign(seen=lambda d: d.profile_id.isin(seen))
            rows.append(q)
    d = pd.concat(rows)
    out = []
    for (e, m, s), g in d[d.model.isin(['CompostGATE', 'Six-expert equal average'])].groupby(['endpoint', 'model', 'seen']):
        per = [r2(h) for _, h in g.groupby('seed')]
        out.append(dict(endpoint=e, model=m, system_in_training=bool(s), observations_per_seed=len(g) / len(SEEDS),
                        r2_mean=np.mean(per), r2_sd=np.std(per, ddof=1), mae=float(np.abs(g.y_true - g.y_pred).mean())))
    return pd.DataFrame(out)


def size_summary():
    m = pd.read_csv(OUT / 'size_matched' / 'replicate_metrics.csv')
    per_seed = m.groupby(['seed', 'endpoint', 'design', 'size_label']).agg(r2=('r2', 'mean'), rmse=('rmse', 'mean'),
                                                                         train_configurations=('train_configurations', 'mean')).reset_index()
    ten = per_seed[per_seed.size_label == 'matched'].groupby(['endpoint', 'design']).agg(
        r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'), rmse_mean=('rmse', 'mean'), train_configurations=('train_configurations', 'mean'),
        seeds=('seed', 'nunique')).reset_index()
    curve = m[(m.seed == BASE) & (m.design == 'Random available-case XGBoost')].groupby(['endpoint', 'size_label']).agg(
        r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'), r2_p05=('r2', lambda v: v.quantile(.05)), r2_p95=('r2', lambda v: v.quantile(.95)),
        rmse_mean=('rmse', 'mean'), train_configurations=('train_configurations', 'mean'), replicates=('replicate', 'nunique')).reset_index()
    # Paired, per seed: size-matched random subset minus complete-case XGBoost.
    wide = per_seed[per_seed.size_label == 'matched'].pivot_table(index=['seed', 'endpoint'], columns='design', values='r2').reset_index()
    wide['random_minus_complete'] = wide['Random available-case XGBoost'] - wide['Complete-case XGBoost']
    return ten, curve.sort_values(['endpoint', 'train_configurations']), wide


def balance_summary():
    m = pd.concat([pd.read_csv(OUT / 'balance_exclusion' / f'seed_{s}' / 'overall_metrics.csv') for s in SEEDS])
    m = m[m.model.isin(['CompostGATE', 'Six-expert equal average'])]
    return m.groupby(['analysis', 'endpoint', 'model']).agg(r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'), rmse_mean=('rmse', 'mean'),
                                                            n=('n', 'first'), seeds=('seed', 'nunique')).reset_index()


def conversion_table():
    o = pd.read_csv(ROOT / 'data/processed/heterogeneous_observations.csv')
    mb = pd.read_csv(CACHE / 'mass_balance_rows.csv')
    c, n = mb[mb.element == 'carbon'], mb[mb.element == 'nitrogen']
    tc0 = float(o.loc[o.endpoint == 'CO2', 'Initial TC (%)'].median()); tn0 = float(o.loc[o.endpoint == 'TN', 'Initial TN (%)'].median())
    ch4 = (c.CH4 / c.TC).quantile([.25, .5, .75]).to_numpy(); n2o = (n.N2O / n.TN).quantile([.25, .5, .75]).to_numpy()
    nh3 = (n.NH3 / n.TN).quantile([.25, .5, .75]).to_numpy()
    gwp_ch4, gwp_n2o, ef4 = 27.0, 273.0, 0.010
    c_pp, n_pp = 0.1 * tc0, 0.1 * tn0  # kg element per t DM per percentage point of loss (1 t x pool% x 1%)
    co2eq_c = c_pp * ch4 * 16 / 12 * gwp_ch4
    co2eq_n_direct = n_pp * n2o * 44 / 28 * gwp_n2o
    co2eq_n_indirect = n_pp * nh3 * ef4 * 44 / 28 * gwp_n2o
    return dict(initial_tc_pct=tc0, initial_tn_pct=tn0, kg_c_per_pp=c_pp, kg_n_per_pp=n_pp,
                ch4_share_q=ch4.tolist(), n2o_share_q=n2o.tolist(), nh3_share_q=nh3.tolist(),
                co2eq_per_pp_tc_q=co2eq_c.tolist(), co2eq_per_pp_tn_direct_q=co2eq_n_direct.tolist(),
                co2eq_per_pp_tn_indirect_q=co2eq_n_indirect.tolist(),
                co2eq_per_pp_tn_total_median=float(co2eq_n_direct[1] + co2eq_n_indirect[1]),
                urea_per_pp_kg=n_pp / 0.46, biogenic_co2_per_pp_tc_kg=c_pp * 44 / 12,
                n_carbon_configs=int(len(c)), n_nitrogen_configs=int(len(n)), gwp_ch4=gwp_ch4, gwp_n2o=gwp_n2o, ef4=ef4)


BASE = 20260809


def main(parts=('paired', 'thresholds', 'graph', 'system', 'size', 'balance', 'conformal', 'importance', 'conversion')):
    pd.set_option('display.width', 250)
    numbers_path = OUT / 'revision_numbers.json'
    numbers = json.loads(numbers_path.read_text(encoding='utf-8')) if numbers_path.exists() else {}
    predictions = cached_predictions()
    if 'paired' in parts:
        folder = OUT / 'paired_ten_seed'; folder.mkdir(parents=True, exist_ok=True)
        per_seed, summary, stages, stage_summary = paired_ten_seed(predictions)
        per_seed.to_csv(folder / 'contrast_per_seed.csv', index=False)
        summary.to_csv(folder / 'contrast_summary.csv', index=False)
        stages.to_csv(folder / 'stage_per_seed.csv', index=False)
        stage_summary.to_csv(folder / 'stage_summary.csv', index=False)
        numbers['paired'] = summary.to_dict('records'); numbers['stages'] = stage_summary.to_dict('records')
        print(stage_summary.round(3).to_string(index=False)); print(summary.round(3).to_string(index=False))
    if 'thresholds' in parts:
        dist, sens = thresholds_summary()
        dist.to_csv(OUT / 'thresholds' / 'inner_gain_distribution.csv', index=False)
        sens.to_csv(OUT / 'thresholds' / 'threshold_sensitivity.csv', index=False)
        numbers['inner_gains'] = dist.to_dict('records'); numbers['threshold_sensitivity'] = sens.to_dict('records')
        print(dist.round(3).to_string(index=False)); print(sens.round(3).to_string(index=False))
    if 'graph' in parts:
        graph = graph_summary(); graph.to_csv(OUT / 'thresholds' / 'graph_stability.csv', index=False)
        numbers['graph'] = graph.to_dict('records'); print(graph.round(3).to_string(index=False))
    if 'system' in parts:
        per, summary, folds, meta, systems = system_summary(predictions)
        per.to_csv(OUT / 'system_blocked' / 'per_seed_metrics.csv', index=False)
        summary.to_csv(OUT / 'system_blocked' / 'summary.csv', index=False)
        folds.to_csv(OUT / 'system_blocked' / 'fold_r2.csv', index=False)
        seen = seen_system_summary(predictions, systems); seen.to_csv(OUT / 'system_blocked' / 'configuration_blocked_by_system_novelty.csv', index=False)
        numbers['system'] = summary.to_dict('records'); numbers['system_meta'] = meta; numbers['seen_system'] = seen.to_dict('records')
        print(meta); print(summary.round(3).to_string(index=False)); print(seen.round(3).to_string(index=False))
        print(folds.groupby('endpoint').r2.describe().round(3))
    if 'size' in parts:
        ten, curve, wide = size_summary()
        ten.to_csv(OUT / 'size_matched' / 'ten_seed_summary.csv', index=False)
        curve.to_csv(OUT / 'size_matched' / 'learning_curve_reference.csv', index=False)
        wide.to_csv(OUT / 'size_matched' / 'paired_random_minus_complete.csv', index=False)
        numbers['size_ten'] = ten.to_dict('records'); numbers['size_curve'] = curve.to_dict('records')
        numbers['size_paired'] = wide.groupby('endpoint').random_minus_complete.agg(['mean', 'std', 'min', 'max']).reset_index().to_dict('records')
        print(ten.round(3).to_string(index=False)); print(curve.round(3).to_string(index=False))
        print(wide.groupby('endpoint').random_minus_complete.describe().round(3))
    if 'balance' in parts:
        bal = balance_summary(); bal.to_csv(OUT / 'balance_exclusion' / 'summary.csv', index=False)
        numbers['balance'] = bal.to_dict('records'); print(bal.round(3).to_string(index=False))
    if 'conformal' in parts:
        conf = pd.read_csv(OUT / 'normalized_conformal' / 'coverage_summary.csv')
        numbers['conformal'] = conf.to_dict('records'); print(conf.round(3).to_string(index=False))
    if 'importance' in parts:
        imp = pd.read_csv(OUT / 'grouped_importance' / 'permutation_summary.csv')
        loco = pd.read_csv(OUT / 'grouped_importance' / 'leave_group_out_summary.csv')
        numbers['importance'] = imp.to_dict('records'); numbers['loco'] = loco.to_dict('records')
    if 'conversion' in parts:
        numbers['conversion'] = conversion_table(); print(numbers['conversion'])
    numbers_path.write_text(json.dumps(numbers, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main(tuple(sys.argv[1:]) or ('paired', 'thresholds', 'graph', 'system', 'size', 'balance', 'conformal', 'importance', 'conversion'))
