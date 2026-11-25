"""Count the fitted parameters of the reference-split pipeline (second BT revision, 25 November 2026).

Refits the reference seed (20260809) exactly as in run_evidence_revision_20260912.py, records every
fitted model, checks that the CompostGATE predictions reproduce the cached ones, and counts per outer fold:
expert weights, graph edges, gates, residual-head coefficients and the size of the tree experts.
Raw data, the implementation and earlier outputs are not modified.
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_evidence_revision_20260912 as runner  # noqa: E402

core = runner.core
OUT = ROOT / 'tables/revision2_bt_20261125'
OUT.mkdir(parents=True, exist_ok=True)
SEED = runner.BASE_SEED

made_experts, made_heads, graphs = [], [], []
_make = core.Candidate.make
def make_expert(self, features, seed):
    pipe = _make(self, features, seed)
    made_experts.append(dict(name=self.name, model=self.model, seed=int(seed), pipe=pipe))
    return pipe
core.Candidate.make = make_expert

_make_head = core.make_calibrator
def make_head(name, seed):
    pipe = _make_head(name, seed)
    made_heads.append(dict(name=name, seed=int(seed), pipe=pipe))
    return pipe
core.make_calibrator = make_head
runner.namespace['make_calibrator'] = make_head

_graph = core.learn_task_graph
def learn_graph(*args, **kwargs):
    adjacency, overlap = _graph(*args, **kwargs)
    graphs.append(adjacency.copy())
    return adjacency, overlap
core.learn_task_graph = learn_graph


def tree_size(model_name, estimator):
    """Return (trees, split nodes, leaves) of a fitted tree ensemble."""
    if model_name.startswith('XGB') or model_name == 'XGBoost':
        frame = estimator.get_booster().trees_to_dataframe()
        leaves = int((frame.Feature == 'Leaf').sum())
        return int(frame.Tree.nunique()), int(len(frame) - leaves), leaves
    if model_name == 'LightGBM':
        info = estimator.booster_.dump_model()['tree_info']
        leaves = int(sum(t['num_leaves'] for t in info))
        return len(info), leaves - len(info), leaves
    if model_name == 'ExtraTrees':
        trees = estimator.estimators_
        leaves = int(sum(t.tree_.n_leaves for t in trees))
        nodes = int(sum(t.tree_.node_count for t in trees))
        return len(trees), nodes - leaves, leaves
    raise KeyError(model_name)


obs, common, union = core.load_observations()
obs['observation_id'] = np.arange(len(obs))
fmap = core.deterministic_fold_map(obs.profile_id.to_numpy(), 5, SEED)
assert np.array_equal(obs.fold, obs.profile_id.map(fmap))
obs['role'] = 'test'
cached_folder = ROOT / f'tables/evidence_revision_20260912/repeat_seed_{SEED}'

fold_rows, expert_rows, head_rows = [], [], []
max_difference = 0.0
for fold in range(1, 6):
    made_experts.clear(); made_heads.clear(); graphs.clear()
    pred, weights, gates = runner.fit_partition(obs[obs.fold != fold], obs[obs.fold == fold], common, union, fold, SEED)
    cached = pd.read_csv(cached_folder / f'fold_{fold}_predictions.csv')
    keys = ['endpoint', 'model', 'observation_id']
    merged = pred.merge(cached[keys + ['y_pred']], on=keys, suffixes=('', '_cached'))
    assert len(merged) == len(pred)
    max_difference = max(max_difference, float(np.max(np.abs(merged.y_pred - merged.y_pred_cached))))

    # Final expert fits use seed + 1000*fold + 900 + candidate index; inner fits use other offsets.
    finals = [m for m in made_experts if m['seed'] - SEED - 1000 * fold - 900 in range(6)]
    assert len(finals) == 42, len(finals)
    for k, m in enumerate(finals):
        trees, splits, leaves = tree_size(m['model'], m['pipe'].named_steps['model'])
        expert_rows.append(dict(outer_fold=fold, endpoint=core.ENDPOINT_ORDER[k // 6], expert=m['name'], trees=trees,
                                split_nodes=splits, leaves=leaves))

    adjacency = graphs[-1]
    upper = adjacency[np.triu_indices(7, 1)]
    w = weights.weight.to_numpy()

    # Final residual heads use seed + 1000*fold + 100*task + 99, fitted independent first, then graph.
    finals = [h for h in made_heads if (h['seed'] - SEED - 1000 * fold) % 100 == 99]
    assert len(finals) == 4, len(finals)
    gate_table = gates.reset_index(drop=True)
    for h, g in zip(finals, gate_table.itertuples(index=False)):
        assert h['name'] == g.selected_residual_model
        est = h['pipe'].named_steps['model']
        if h['name'] == 'Huber':
            coef = np.r_[est.coef_, est.intercept_]
            trees = splits = leaves = 0
            nominal, effective = len(coef), int(np.sum(np.abs(coef) > 1e-10))
        else:
            trees, splits, leaves = tree_size(h['name'], est)
            nominal = effective = splits + leaves
        head_rows.append(dict(outer_fold=fold, endpoint=g.endpoint, head=g.calibrator, model=h['name'], gate=g.gate,
                              inputs=int(h['pipe'].named_steps['scale'].n_features_in_), parameters=nominal,
                              nonzero_parameters=effective, trees=trees, split_nodes=splits, leaves=leaves))
    fold_rows.append(dict(outer_fold=fold, expert_weights=len(w), free_expert_weights=len(w) - 7,
                          nonzero_expert_weights=int(np.sum(w > 1e-10)), candidate_edges=len(upper),
                          estimated_edges=int(np.sum(np.abs(upper) > 0)), gates=len(gate_table),
                          open_gates=int(np.sum(gate_table.gate > 0))))
    print(f'fold {fold} done; max prediction difference so far {max_difference:.2e}', flush=True)

experts = pd.DataFrame(expert_rows); heads = pd.DataFrame(head_rows); folds = pd.DataFrame(fold_rows)
experts.to_csv(OUT / 'expert_tree_sizes.csv', index=False)
heads.to_csv(OUT / 'residual_heads.csv', index=False)
folds.to_csv(OUT / 'combination_parameters.csv', index=False)
per_fold_experts = experts.groupby('outer_fold')[['trees', 'split_nodes', 'leaves']].sum()
per_fold_heads = heads.groupby('outer_fold').parameters.sum()
summary = dict(
    seed=SEED,
    maximum_absolute_prediction_difference_vs_cache=max_difference,
    expert_models_per_fold=42,
    expert_trees_per_fold=per_fold_experts.trees.mean(),
    expert_split_nodes_per_fold=dict(mean=per_fold_experts.split_nodes.mean(), min=int(per_fold_experts.split_nodes.min()), max=int(per_fold_experts.split_nodes.max())),
    expert_leaves_per_fold=dict(mean=per_fold_experts.leaves.mean(), min=int(per_fold_experts.leaves.min()), max=int(per_fold_experts.leaves.max())),
    expert_leaves_by_family=experts.assign(family=experts.expert.str.split('-').str[0]).groupby(['outer_fold', 'family']).leaves.sum().groupby('family').mean().to_dict(),
    expert_leaves_by_endpoint=experts.groupby(['outer_fold', 'endpoint']).leaves.sum().groupby('endpoint').mean().to_dict(),
    combination=folds.mean(numeric_only=True).to_dict(),
    residual_head_parameters_per_fold=dict(mean=float(per_fold_heads.mean()), min=int(per_fold_heads.min()), max=int(per_fold_heads.max())),
    residual_heads=heads.groupby(['head', 'model']).agg(n=('parameters', 'size'), parameters=('parameters', 'mean'), nonzero=('nonzero_parameters', 'mean'), inputs=('inputs', 'mean')).reset_index().to_dict('records'),
)
(OUT / 'parameter_counts.json').write_text(json.dumps(summary, indent=2, default=float), encoding='utf-8')
print(json.dumps(summary, indent=2, default=float))
assert max_difference < 1e-5, max_difference
