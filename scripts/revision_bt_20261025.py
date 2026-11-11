"""Bioresource Technology revision analyses (25 October 2026).

The historical implementation and data remain unchanged. Each mode re-uses the
fitting code of run_compostgate.py and the partition logic of
run_evidence_revision_20260912.py and adds one reviewer-requested check:

thresholds   gate-threshold sensitivity, raw inner gains and residual graphs
             for the ten configuration-blocked seeds; the 0.25% threshold must
             reproduce the cached full-pipeline predictions.
system       outer and inner folds blocked by a process-system proxy (feedstock
             combination, scale, method, ventilation type and enclosure).
balance      reference folds refitted without the six configurations that
             violate an elemental balance inequality.
size         complete-case, size-matched random and learning-curve controls.
conformal    split-conformal intervals with locally normalized scores.
importance   grouped permutation and leave-group-out refits of the routed
             ensemble used for process interpretation.
"""
from pathlib import Path
import argparse, json, math, sys, time
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_compostgate as core
import inspect

OUT = ROOT / 'tables/revision_bt_20261025'
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / 'tables/evidence_revision_20260912'
BASE_SEED = 20260809
SEEDS = list(range(20260809, 20260819))
THRESHOLDS = [0.0, 0.001, 0.0025, 0.005, 0.01]
SYSTEM_KEYS = ['Material_Main', 'Material_2', 'Material_3', 'Composting Method',
               'Compost volume (m3)', 'V1_Ventilation Type', 'M1_is Enclosed']

# Expose the six candidate predictions for queries and cross-fitted training rows.
source = inspect.getsource(core.fit_endpoint_experts)
assert source.count('candidate_test_predictions[:, xgb_common_index]') == 1
source = source.replace('candidate_test_predictions[:, xgb_common_index]',
                        '(candidate_test_predictions, candidate_train_predictions)')
namespace = core.__dict__.copy()
exec(compile(source, '<expose_candidate_predictions>', 'exec'), namespace)
fit_experts = namespace['fit_endpoint_experts']
ORIGINAL_FOLD_MAP = core.deterministic_fold_map


def set_seed(seed):
    core.SEED = seed
    namespace['SEED'] = seed


def set_fold_map(function):
    core.deterministic_fold_map = function
    namespace['deterministic_fold_map'] = function


def calibrate(endpoint, outer_fold, train_data, test_data, train_base, test_base,
              train_z, test_z, adjacency, target_scale, graph, threshold):
    """fit_gated_calibrator with an explicit threshold and raw inner gains."""
    task_index = core.ENDPOINT_ORDER.index(endpoint)
    x_train = core.meta_features(train_z, adjacency, task_index, graph=graph)
    x_test = core.meta_features(test_z, adjacency, task_index, graph=graph)
    residual = (train_data['target'].to_numpy() - train_base) / target_scale
    weights = core.collision_weights(train_data)
    profile_map = core.deterministic_fold_map(
        train_data['profile_id'].to_numpy(),
        n_splits=min(core.META_SPLITS, train_data['profile_id'].nunique()),
        seed=core.SEED + 7000 + outer_fold * 100 + task_index)
    y = train_data['target'].to_numpy()
    base_rmse = core.rmse(y, train_base)
    names = ['Huber'] if not graph else ['Huber', 'XGB-stump', 'XGB-shallow']
    results, corrections, raw = [], {}, []
    for candidate_index, name in enumerate(names):
        oof = np.full(len(train_data), np.nan)
        for fold in sorted(set(profile_map.values())):
            validation = train_data['profile_id'].map(profile_map).to_numpy() == fold
            model = core.make_calibrator(
                name, seed=core.SEED + outer_fold * 1000 + task_index * 100 + fold * 10 + candidate_index)
            model.fit(x_train[~validation], residual[~validation], model__sample_weight=weights[~validation])
            oof[validation] = model.predict(x_train[validation])
        correction = oof * target_scale
        denominator = float(np.dot(correction, correction))
        gate = 0.0 if denominator <= 1e-12 else float(np.clip(np.dot(y - train_base, correction) / denominator, 0, 1))
        gated_rmse = core.rmse(y, train_base + gate * correction)
        gain = (base_rmse - gated_rmse) / max(base_rmse, 1e-12)
        raw.append(dict(candidate=name, raw_gate=gate, raw_gated_rmse=gated_rmse, relative_gain=gain))
        if gain < threshold:
            gate, gated_rmse = 0.0, base_rmse
        results.append((gated_rmse, name, gate))
        corrections[name] = correction
    gated_rmse, selected, gate = min(results, key=lambda item: item[0])
    final = core.make_calibrator(selected, seed=core.SEED + outer_fold * 1000 + task_index * 100 + 99)
    final.fit(x_train, residual, model__sample_weight=weights)
    prediction = test_base + gate * final.predict(x_test) * target_scale
    train_oof = train_base + gate * corrections[selected]
    return prediction, train_oof, gate, base_rmse, gated_rmse, selected, raw


def fit_experts_all(train, query, common, union, fold):
    """Expert stage of run_evidence_revision.fit_partition with extra outputs."""
    tr = np.zeros((len(train), 7)); te = np.zeros((len(query), 7))
    means = np.zeros(7); scales = np.zeros(7)
    candidates, candidates_train, weights = {}, {}, []
    for i, e in enumerate(core.ENDPOINT_ORDER):
        own = train[train.endpoint == e]
        means[i] = own.target.mean(); scales[i] = max(own.target.std(ddof=1), 1e-12)
        tr[:, i], te[:, i], _, wr, (cand_test, cand_train) = fit_experts(e, fold, train, query, common, union)
        candidates[e] = cand_test; candidates_train[e] = cand_train
        weights.extend(wr)
    adjacency, overlap = core.learn_task_graph(train, tr, means, scales)
    return dict(tr=tr, te=te, means=means, scales=scales, candidates=candidates,
                candidates_train=candidates_train, weights=weights, adjacency=adjacency, overlap=overlap)


def residual_stage(train, query, fold, ex, threshold=core.MIN_RELATIVE_META_GAIN):
    tz = core.standardized_context(ex['tr'], ex['means'], ex['scales'])
    qz = core.standardized_context(ex['te'], ex['means'], ex['scales'])
    out = {}
    for e in core.PRIMARY_ENDPOINTS:
        i = core.ENDPOINT_ORDER.index(e)
        tm = train.endpoint.to_numpy() == e; qm = query.endpoint.to_numpy() == e
        own = train.loc[tm].reset_index(drop=True); test = query.loc[qm].reset_index(drop=True)
        ip, itr, ig, ibr, igr, iname, iraw = calibrate(e, fold, own, test, ex['tr'][tm, i], ex['te'][qm, i],
                                                       tz[tm], qz[qm], ex['adjacency'], ex['scales'][i], False, threshold)
        gp, gtr, gg, gbr, ggr, gname, graw = calibrate(e, fold, own, test, itr, ip, tz[tm], qz[qm],
                                                       ex['adjacency'], ex['scales'][i], True, threshold)
        cp = ex['candidates'][e][qm]
        out[e] = dict(own=own, test=test, train_mask=tm, query_mask=qm,
                      predictions={'XGBoost-common': cp[:, 0], 'Six-expert equal average': cp.mean(axis=1),
                                   'Expert ensemble': ex['te'][qm, i], 'Independent gated': ip, 'CompostGATE': gp},
                      train_oof={'Expert ensemble': ex['tr'][tm, i], 'Independent gated': itr, 'CompostGATE': gtr},
                      gates=[dict(calibrator='Independent', gate=ig, base_rmse=ibr, gated_rmse=igr, model=iname, raw=iraw),
                             dict(calibrator='TaskGraph', gate=gg, base_rmse=gbr, gated_rmse=ggr, model=gname, raw=graw)])
    return out


def prediction_frame(stage, seed, fold, extra=None):
    rows = []
    for e, item in stage.items():
        for name, values in item['predictions'].items():
            for row, value in zip(item['test'].itertuples(index=False), values):
                record = dict(seed=seed, outer_fold=fold, endpoint=e, model=name,
                              observation_id=int(row.observation_id), profile_id=int(row.profile_id),
                              y_true=float(row.target), y_pred=float(value))
                if extra: record.update(extra)
                rows.append(record)
    return pd.DataFrame(rows)


def load():
    obs, common, union = core.load_observations()
    obs['observation_id'] = np.arange(len(obs))
    return obs, common, union


def metrics(frame, keys):
    rows = []
    for key, g in frame.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(keys, key), n=len(g), r2=core.safe_r2(g.y_true.to_numpy(), g.y_pred.to_numpy()),
                         rmse=core.rmse(g.y_true, g.y_pred), mae=float(np.abs(g.y_true - g.y_pred).mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- thresholds
def run_thresholds(seed):
    folder = OUT / 'thresholds' / f'seed_{seed}'; folder.mkdir(parents=True, exist_ok=True)
    obs, common, union = load()
    fmap = ORIGINAL_FOLD_MAP(obs.profile_id.to_numpy(), 5, seed)
    obs['fold'] = obs.profile_id.map(fmap)
    for fold in range(1, 6):
        target = folder / f'fold_{fold}_predictions.csv'
        if target.exists():
            continue
        started = time.perf_counter(); set_seed(seed)
        train = obs[obs.fold != fold].reset_index(drop=True); query = obs[obs.fold == fold].reset_index(drop=True)
        ex = fit_experts_all(train, query, common, union, fold)
        edge_rows = [dict(seed=seed, outer_fold=fold, source=a, target=b, weight=float(ex['adjacency'][i, j]),
                          overlap=int(ex['overlap'][i, j]))
                     for i, a in enumerate(core.ENDPOINT_ORDER) for j, b in enumerate(core.ENDPOINT_ORDER) if i < j]
        pd.DataFrame(edge_rows).to_csv(folder / f'fold_{fold}_graph.csv', index=False)
        frames, gate_rows = [], []
        for threshold in THRESHOLDS:
            stage = residual_stage(train, query, fold, ex, threshold)
            frames.append(prediction_frame(stage, seed, fold, dict(threshold=threshold)))
            for e, item in stage.items():
                for g in item['gates']:
                    for r in g['raw']:
                        gate_rows.append(dict(seed=seed, outer_fold=fold, endpoint=e, threshold=threshold,
                                              calibrator=g['calibrator'], applied_gate=g['gate'], selected_model=g['model'],
                                              base_rmse=g['base_rmse'], gated_rmse=g['gated_rmse'], **r))
        pd.DataFrame(gate_rows).to_csv(folder / f'fold_{fold}_gates.csv', index=False)
        pd.concat(frames).to_csv(target, index=False)
        print(f'thresholds seed={seed} fold={fold} seconds={time.perf_counter() - started:.1f}', flush=True)
    predictions = pd.concat([pd.read_csv(folder / f'fold_{f}_predictions.csv') for f in range(1, 6)])
    cached = pd.concat([pd.read_csv(CACHE / f'repeat_seed_{seed}' / f'fold_{f}_predictions.csv') for f in range(1, 6)])
    keys = ['endpoint', 'model', 'observation_id']
    check = predictions[predictions.threshold == 0.0025].merge(cached[keys + ['y_pred']], on=keys, suffixes=('', '_cached'))
    assert len(check) == len(predictions[predictions.threshold == 0.0025])
    difference = float(np.max(np.abs(check.y_pred - check.y_pred_cached)))
    (folder / 'reproduction.json').write_text(json.dumps(dict(seed=seed, max_abs_difference_pp=difference,
                                                              matched=difference < 1e-4), indent=2), encoding='utf-8')
    assert difference < 1e-4, difference  # floating-point tolerance in percentage points
    print(f'thresholds seed={seed} reproduction max difference={difference:.2e}', flush=True)


# ------------------------------------------------------------ process system
def system_ids(obs):
    key = obs[SYSTEM_KEYS].astype(str).agg('|'.join, axis=1)
    codes = {value: index for index, value in enumerate(sorted(key.unique()))}
    return dict(zip(obs.profile_id, key.map(codes)))


def balanced_group_folds(groups_by_profile, n_splits, seed):
    """Assign whole process-system groups to folds with balanced configuration counts."""
    groups = pd.Series(groups_by_profile).groupby(lambda pid: groups_by_profile[pid]).size()
    rng = np.random.default_rng(seed)
    order = groups.index.to_numpy()[rng.permutation(len(groups))]
    order = sorted(order, key=lambda g: -groups[g])
    load_ = np.zeros(n_splits); assignment = {}
    for g in order:
        fold = int(np.argmin(load_)); assignment[g] = fold + 1; load_[fold] += groups[g]
    return {pid: assignment[g] for pid, g in groups_by_profile.items()}


def run_system(seed):
    folder = OUT / 'system_blocked' / f'seed_{seed}'; folder.mkdir(parents=True, exist_ok=True)
    obs, common, union = load()
    sys_map = system_ids(obs)

    def grouped_map(profile_ids, n_splits, seed):
        unique = sorted(set(int(v) for v in profile_ids))
        groups = np.array(sorted(set(sys_map[p] for p in unique)))
        if len(groups) < n_splits:
            return ORIGINAL_FOLD_MAP(profile_ids, n_splits, seed)
        splitter = core.KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        gfold = {}
        for f, (_, val) in enumerate(splitter.split(groups), start=1):
            for g in groups[val]: gfold[int(g)] = f
        return {p: gfold[sys_map[p]] for p in unique}

    fmap = balanced_group_folds({int(p): sys_map[p] for p in obs.profile_id.unique()}, 5, seed)
    obs['fold'] = obs.profile_id.map(fmap)
    obs['system_id'] = obs.profile_id.map(sys_map)
    obs[['observation_id', 'profile_id', 'system_id', 'endpoint', 'fold']].to_csv(folder / 'fold_manifest.csv', index=False)
    for fold in range(1, 6):
        target = folder / f'fold_{fold}_predictions.csv'
        if target.exists():
            continue
        started = time.perf_counter(); set_seed(seed); set_fold_map(grouped_map)
        train = obs[obs.fold != fold].reset_index(drop=True); query = obs[obs.fold == fold].reset_index(drop=True)
        assert set(train.system_id).isdisjoint(query.system_id)
        ex = fit_experts_all(train, query, common, union, fold)
        stage = residual_stage(train, query, fold, ex)
        set_fold_map(ORIGINAL_FOLD_MAP)
        frame = prediction_frame(stage, seed, fold)
        frame.to_csv(target, index=False)
        gates = [dict(seed=seed, outer_fold=fold, endpoint=e, calibrator=g['calibrator'], gate=g['gate'], model=g['model'])
                 for e, item in stage.items() for g in item['gates']]
        pd.DataFrame(gates).to_csv(folder / f'fold_{fold}_gates.csv', index=False)
        print(f'system seed={seed} fold={fold} seconds={time.perf_counter() - started:.1f}', flush=True)
    predictions = pd.concat([pd.read_csv(folder / f'fold_{f}_predictions.csv') for f in range(1, 6)])
    result = metrics(predictions, ['endpoint', 'model']); result.insert(0, 'seed', seed)
    result.to_csv(folder / 'overall_metrics.csv', index=False)
    print(result.to_string(index=False), flush=True)


# -------------------------------------------------------- balance exclusion
def run_balance(seed):
    folder = OUT / 'balance_exclusion' / f'seed_{seed}'; folder.mkdir(parents=True, exist_ok=True)
    obs, common, union = load()
    rows = pd.read_csv(CACHE / 'mass_balance_rows.csv')
    excluded = sorted(int(p) for p in rows.loc[rows.excess_pp > 1e-9, 'profile_id'])
    assert len(excluded) == 6
    fmap = ORIGINAL_FOLD_MAP(obs.profile_id.to_numpy(), 5, seed)
    obs['fold'] = obs.profile_id.map(fmap)
    kept = obs[~obs.profile_id.isin(excluded)].reset_index(drop=True)
    for fold in range(1, 6):
        target = folder / f'fold_{fold}_predictions.csv'
        if target.exists():
            continue
        started = time.perf_counter(); set_seed(seed)
        train = kept[kept.fold != fold].reset_index(drop=True); query = kept[kept.fold == fold].reset_index(drop=True)
        ex = fit_experts_all(train, query, common, union, fold)
        stage = residual_stage(train, query, fold, ex)
        prediction_frame(stage, seed, fold).to_csv(target, index=False)
        print(f'balance seed={seed} fold={fold} seconds={time.perf_counter() - started:.1f}', flush=True)
    refit = pd.concat([pd.read_csv(folder / f'fold_{f}_predictions.csv') for f in range(1, 6)])
    cached = pd.concat([pd.read_csv(CACHE / f'repeat_seed_{seed}' / f'fold_{f}_predictions.csv') for f in range(1, 6)])
    cached = cached[cached.model.isin(refit.model.unique())]
    rows_ = []
    for label, frame in [('All observations, original fit', cached),
                         ('Excluding six configurations, original fit', cached[~cached.profile_id.isin(excluded)]),
                         ('Excluding six configurations, refitted', refit)]:
        m = metrics(frame, ['endpoint', 'model']); m.insert(0, 'analysis', label); m.insert(0, 'seed', seed); rows_.append(m)
    pd.concat(rows_).to_csv(folder / 'overall_metrics.csv', index=False)
    (folder / 'excluded_profiles.json').write_text(json.dumps(excluded), encoding='utf-8')
    print(pd.concat(rows_).to_string(index=False), flush=True)


# ------------------------------------------------------- size-matched controls
def xgb_common(common, seed):
    return core.Candidate('XGBoost', 'common').make(common, seed=seed)


def run_size():
    folder = OUT / 'size_matched'; folder.mkdir(parents=True, exist_ok=True)
    obs, common, union = load()
    complete = obs.groupby('profile_id').endpoint.nunique()
    complete_ids = set(complete[complete == 7].index)
    rows = []
    for seed in SEEDS:
        fmap = ORIGINAL_FOLD_MAP(obs.profile_id.to_numpy(), 5, seed)
        obs['fold'] = obs.profile_id.map(fmap)
        rng = np.random.default_rng(seed + 31000)
        for fold in range(1, 6):
            for e in core.PRIMARY_ENDPOINTS:
                own = obs[(obs.endpoint == e) & (obs.fold != fold)]
                test = obs[(obs.endpoint == e) & (obs.fold == fold)]
                fit_seed = seed + fold * 1000 + 900
                cc = own[own.profile_id.isin(complete_ids)]
                n_cc = cc.profile_id.nunique()
                base = dict(seed=seed, outer_fold=fold, endpoint=e, complete_configurations=n_cc,
                            available_configurations=own.profile_id.nunique())

                def record(design, size, rep, prediction, label='matched'):
                    for row, value in zip(test.itertuples(index=False), prediction):
                        rows.append(dict(base, design=design, size_label=label, train_configurations=size, replicate=rep,
                                         observation_id=int(row.observation_id), y_true=float(row.target), y_pred=float(value)))

                model = xgb_common(common, fit_seed).fit(cc[common], cc.target); record('Complete-case XGBoost', n_cc, 0, model.predict(test[common]))
                record('Complete-case training mean', n_cc, 0, np.repeat(cc.target.mean(), len(test)))
                ridge = Pipeline([('prep', core.make_preprocessor(common)), ('scale', StandardScaler()),
                                  ('model', RidgeCV(alphas=np.logspace(-2, 4, 25)))]).fit(cc[common], cc.target)
                record('Complete-case ridge', n_cc, 0, ridge.predict(test[common]))
                et = Pipeline([('prep', core.make_preprocessor(common)),
                               ('model', ExtraTreesRegressor(n_estimators=360, min_samples_leaf=2, max_features=0.8,
                                                             random_state=fit_seed, n_jobs=2))]).fit(cc[common], cc.target)
                record('Complete-case ExtraTrees', n_cc, 0, et.predict(test[common]))
                ids = np.array(sorted(own.profile_id.unique()))
                sizes = [('matched', n_cc)] if seed != BASE_SEED else                     [('matched', n_cc), ('2x matched', 2 * n_cc), ('4x matched', 4 * n_cc), ('100', 100), ('150', 150), ('all', len(ids))]
                for label, size in sizes:
                    size = min(size, len(ids))
                    reps = 1 if size == len(ids) else (30 if seed == BASE_SEED else 20)
                    for rep in range(reps):
                        chosen = set(rng.choice(ids, size=size, replace=False))
                        sub = own[own.profile_id.isin(chosen)]
                        model = xgb_common(common, fit_seed).fit(sub[common], sub.target)
                        record('Random available-case XGBoost', size, rep, model.predict(test[common]), label)
                print(f'size seed={seed} fold={fold} {e} complete={n_cc}', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / 'predictions.csv.gz', index=False)
    # R2 is pooled across the five outer folds for each seed, design, size and replicate.
    summary = metrics(frame, ['seed', 'endpoint', 'design', 'size_label', 'replicate'])
    sizes = frame.groupby(['seed', 'endpoint', 'design', 'size_label', 'replicate']).train_configurations.mean().reset_index()
    summary = summary.merge(sizes, on=['seed', 'endpoint', 'design', 'size_label', 'replicate'])
    summary.to_csv(folder / 'replicate_metrics.csv', index=False)


# ------------------------------------------------------ normalized conformal
def run_conformal():
    folder = OUT / 'normalized_conformal'; folder.mkdir(parents=True, exist_ok=True)
    obs, common, union = load()
    seed = BASE_SEED
    cached = pd.concat([pd.read_csv(CACHE / 'split_conformal' / f'fold_{f}_predictions.csv') for f in range(1, 6)])
    for fold in range(1, 6):
        target = folder / f'fold_{fold}_scored.csv'
        if target.exists():
            continue
        started = time.perf_counter(); set_seed(seed)
        outer_train = obs[obs.fold != fold].copy(); outer_test = obs[obs.fold == fold].copy()
        ids = np.array(sorted(outer_train.profile_id.unique()))
        rng = np.random.default_rng(seed + 50000 + fold)
        calibration_ids = set(rng.permutation(ids)[:math.ceil(.2 * len(ids))])
        calibration = outer_train[outer_train.profile_id.isin(calibration_ids)].copy()
        proper = outer_train[~outer_train.profile_id.isin(calibration_ids)].copy()
        calibration['role'] = 'calibration'; outer_test['role'] = 'test'; proper['role'] = 'proper_train'
        proper = proper.reset_index(drop=True)
        queries = pd.concat([calibration, outer_test], ignore_index=True)
        ex = fit_experts_all(proper, queries, common, union, fold)
        stage = residual_stage(proper, queries, fold, ex)
        rows = []
        for e, item in stage.items():
            own, test = item['own'], item['test']
            i = core.ENDPOINT_ORDER.index(e)
            sd_train = ex['candidates_train'][e][item['train_mask']].std(axis=1)
            sd_query = ex['candidates'][e][item['query_mask']].std(axis=1)
            for model in ['Expert ensemble', 'CompostGATE']:
                center = item['predictions'][model]
                residual = np.abs(own.target.to_numpy() - item['train_oof'][model])
                # Difficulty model: cross-fitted proper-training |residual| from common predictors,
                # the centre and the expert disagreement; calibration labels are never used.
                xtr = own[common].copy(); xtr['center'] = item['train_oof'][model]; xtr['expert_sd'] = sd_train
                xq = test[common].copy(); xq['center'] = center; xq['expert_sd'] = sd_query
                features = common + ['center', 'expert_sd']
                difficulty = Pipeline([('prep', core.make_preprocessor(features)),
                                       ('model', ExtraTreesRegressor(n_estimators=400, min_samples_leaf=15, max_features=0.6,
                                                                     random_state=seed + fold * 10 + i, n_jobs=4))])
                difficulty.fit(xtr[features], residual)
                floor = float(np.quantile(difficulty.predict(xtr[features]), 0.10))
                sigma_model = np.maximum(difficulty.predict(xq[features]), floor)
                sigma_sd = sd_query + float(np.median(sd_train))
                for j, row in enumerate(test.itertuples(index=False)):
                    rows.append(dict(outer_fold=fold, endpoint=e, model=model, observation_id=int(row.observation_id),
                                     profile_id=int(row.profile_id), role=row.role, y_true=float(row.target),
                                     y_pred=float(center[j]), sigma_difficulty=float(sigma_model[j]),
                                     sigma_expert_sd=float(sigma_sd[j]), expert_sd=float(sd_query[j])))
        scored = pd.DataFrame(rows)
        check = scored.merge(cached.loc[cached.outer_fold == fold, ['endpoint', 'model', 'observation_id', 'role', 'y_pred']],
                             on=['endpoint', 'model', 'observation_id', 'role'], suffixes=('', '_cached'))
        assert len(check) == len(scored)
        assert float(np.max(np.abs(check.y_pred - check.y_pred_cached))) < 1e-5
        scored.to_csv(target, index=False)
        print(f'conformal fold={fold} seconds={time.perf_counter() - started:.1f}', flush=True)
    scored = pd.concat([pd.read_csv(folder / f'fold_{f}_scored.csv') for f in range(1, 6)], ignore_index=True)
    interval_rows, summary = [], []
    for (fold, e, model), g in scored.groupby(['outer_fold', 'endpoint', 'model']):
        cal = g[g.role == 'calibration']; test = g[g.role == 'test']
        for method, column in [('Absolute residual', None), ('Expert-disagreement normalized', 'sigma_expert_sd'),
                               ('Difficulty-model normalized', 'sigma_difficulty')]:
            scale_cal = 1.0 if column is None else cal[column]
            scale_test = np.ones(len(test)) if column is None else test[column].to_numpy()
            score = (np.abs(cal.y_true - cal.y_pred) / scale_cal).groupby(cal.profile_id).max().to_numpy()
            for level in [.8, .95]:
                k = math.ceil((len(score) + 1) * level)
                q = float(np.sort(score)[k - 1]) if k <= len(score) else float('inf')
                half = q * scale_test
                frame = test[['outer_fold', 'endpoint', 'model', 'observation_id', 'profile_id', 'y_true', 'y_pred']].copy()
                frame['method'] = method; frame['level'] = level; frame['half_width_pp'] = half
                frame['covered'] = np.abs(frame.y_true - frame.y_pred) <= half
                interval_rows.append(frame)
    intervals = pd.concat(interval_rows, ignore_index=True)
    intervals.to_csv(folder / 'intervals.csv.gz', index=False)
    for (e, model, method, level), g in intervals.groupby(['endpoint', 'model', 'method', 'level']):
        width = 2 * g.half_width_pp
        error = np.abs(g.y_true - g.y_pred)
        summary.append(dict(endpoint=e, model=model, method=method, level=level, observations=len(g),
                            row_coverage=g.covered.mean(), configuration_coverage=g.groupby('profile_id').covered.all().mean(),
                            mean_width_pp=width.mean(), median_width_pp=width.median(),
                            p10_width_pp=width.quantile(.1), p90_width_pp=width.quantile(.9),
                            spearman_width_abs_error=float(pd.Series(width.to_numpy()).corr(pd.Series(error.to_numpy()), method='spearman'))))
    pd.DataFrame(summary).to_csv(folder / 'coverage_summary.csv', index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


# --------------------------------------------------- grouped importance
GROUPS = {
    'Feedstock codes': ['Material_Main', 'Material_2', 'Material_3'],
    'Additives and rate': ['Additive_1', 'Additive_2', 'Additive_3', 'Additive_4', 'Application Rate (%DW)'],
    'Scale and reactor': ['Compost volume (m3)', 'Composting Method', 'M1_is Enclosed'],
    'Aeration regime': ['V1_Ventilation Type', 'V2_Ventilation Interval (min)', 'V3_Ventilation Duration (min)',
                        'V4_Ventilation Day', 'V5_Ventilation rate (L/min/kg iniDW)'],
    'Duration': ['Period (d)'],
    'Turning variable': ['Turning times'],
    'Initial C/N and moisture': ['Initial C/N (%)', 'Initial Moisture Content (%)'],
}


def association(a, b, categorical):
    """|Spearman| for numeric pairs, correlation ratio for mixed pairs, Cramer's V for categorical pairs."""
    frame = pd.DataFrame({'a': a, 'b': b}).dropna()
    ca, cb = categorical
    if not ca and not cb:
        return abs(frame.a.rank().corr(frame.b.rank()))
    if ca and cb:
        table = pd.crosstab(frame.a, frame.b).to_numpy()
        n = table.sum(); expected = table.sum(1, keepdims=True) @ table.sum(0, keepdims=True) / n
        chi2 = ((table - expected) ** 2 / np.where(expected > 0, expected, 1)).sum()
        k = min(table.shape) - 1
        return float(np.sqrt(chi2 / n / k)) if k > 0 else 0.0
    cat, num = ('a', 'b') if ca else ('b', 'a')
    groups = frame.groupby(cat)[num]
    between = (groups.count() * (groups.mean() - frame[num].mean()) ** 2).sum()
    total = ((frame[num] - frame[num].mean()) ** 2).sum()
    return float(np.sqrt(between / total)) if total > 0 else 0.0


def correlation_groups(data, common, cutoff=0.5):
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    m = np.eye(len(common))
    for i, a in enumerate(common):
        for j, b in enumerate(common):
            if i < j:
                m[i, j] = m[j, i] = association(data[a], data[b], (a in core.CATEGORICAL, b in core.CATEGORICAL))
    m = np.nan_to_num(m, nan=0.0)
    labels = fcluster(linkage(squareform(1 - m, checks=False), 'average'), t=1 - cutoff, criterion='distance')
    groups = {}
    for feature, label in zip(common, labels):
        groups.setdefault(int(label), []).append(feature)
    return {' + '.join(v): v for v in groups.values()}, pd.DataFrame(m, index=common, columns=common)


def run_importance():
    folder = OUT / 'grouped_importance'; folder.mkdir(parents=True, exist_ok=True)
    obs, common, union = load()
    set_seed(BASE_SEED)
    weights = pd.concat([pd.read_csv(CACHE / 'repeat_seed_20260809' / f'fold_{f}_weights.csv') for f in range(1, 6)])
    rows, loco_rows, cluster_tables = [], [], {}
    rng = np.random.default_rng(BASE_SEED + 2200)
    for e in core.PRIMARY_ENDPOINTS:
        data = obs[obs.endpoint == e].reset_index(drop=True)
        target_sd = float(data.target.std(ddof=1))
        corr_groups, matrix = correlation_groups(data, common)
        matrix.to_csv(folder / f'association_{e}.csv')
        cluster_tables[e] = list(corr_groups.keys())
        group_sets = [('Knowledge-based', GROUPS), ('Association clusters (>=0.5)', corr_groups),
                      ('Single predictor', {f: [f] for f in common})]
        for fold in range(1, 6):
            train = data[data.fold != fold].reset_index(drop=True); test = data[data.fold == fold].reset_index(drop=True)
            w = weights[(weights.outer_fold == fold) & (weights.endpoint == e)].set_index('candidate').weight \
                .reindex([c.name for c in core.CANDIDATES]).to_numpy()

            def fit(features_drop=()):
                fitted = []
                for index, candidate in enumerate(core.CANDIDATES):
                    features = [f for f in core.endpoint_features(data, common, union, candidate) if f not in features_drop]
                    estimator = candidate.make(features, seed=BASE_SEED + fold * 1000 + 900 + index)
                    estimator.fit(train[features], train.target); fitted.append((estimator, features))
                return fitted

            def predict(fitted, frame):
                return sum(wt * est.predict(frame[feat]) for wt, (est, feat) in zip(w, fitted) if wt > 1e-10)

            full = fit(); base = core.rmse(test.target, predict(full, test)) / target_sd
            for set_name, groups in group_sets:
                for name, members in groups.items():
                    for repeat in range(10):
                        shuffled = test.copy(); order = rng.permutation(len(test))
                        for member in members:
                            shuffled[member] = test[member].to_numpy()[order]
                        rows.append(dict(endpoint=e, outer_fold=fold, grouping=set_name, group=name, repeat=repeat,
                                         delta_nrmse=core.rmse(test.target, predict(full, shuffled)) / target_sd - base))
            for name, members in GROUPS.items():
                reduced = fit(members)
                loco_rows.append(dict(endpoint=e, outer_fold=fold, group=name,
                                      delta_nrmse=core.rmse(test.target, predict(reduced, test)) / target_sd - base))
            print(f'importance {e} fold={fold}', flush=True)
    importance = pd.DataFrame(rows); loco = pd.DataFrame(loco_rows)
    importance.to_csv(folder / 'permutation_rows.csv', index=False); loco.to_csv(folder / 'leave_group_out_rows.csv', index=False)
    fold_means = importance.groupby(['endpoint', 'grouping', 'group', 'outer_fold']).delta_nrmse.mean().reset_index()
    summary = fold_means.groupby(['endpoint', 'grouping', 'group']).delta_nrmse.agg(['mean', 'std']).reset_index() \
        .sort_values(['endpoint', 'grouping', 'mean'], ascending=[True, True, False])
    summary.to_csv(folder / 'permutation_summary.csv', index=False)
    loco.groupby(['endpoint', 'group']).delta_nrmse.agg(['mean', 'std']).reset_index() \
        .sort_values(['endpoint', 'mean'], ascending=[True, False]).to_csv(folder / 'leave_group_out_summary.csv', index=False)
    (folder / 'association_clusters.json').write_text(json.dumps(cluster_tables, indent=2), encoding='utf-8')
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', required=True, choices=['thresholds', 'system', 'balance', 'size', 'conformal', 'importance'])
    parser.add_argument('--seeds', type=int, nargs='*', default=[BASE_SEED])
    args = parser.parse_args()
    if args.mode == 'thresholds':
        for s in args.seeds: run_thresholds(s)
    elif args.mode == 'system':
        for s in args.seeds: run_system(s)
    elif args.mode == 'balance':
        for s in args.seeds: run_balance(s)
    elif args.mode == 'size':
        run_size()
    elif args.mode == 'conformal':
        run_conformal()
    else:
        run_importance()
