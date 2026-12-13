"""Check saved results against the raw-data protocol and prediction identities."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from run_verified_study import scenario_masks

root=Path('report');verified=root/'verified'
assert hashlib.md5(Path('data/KUKA_payload_dataset.zip').read_bytes()).hexdigest()=='efe9394bf2579f380832eed6d501c614'
f=pd.read_csv(root/'features_verified.csv');a=pd.read_csv(root/'cycle_audit.csv')
raw=np.load(root/'raw_cycles.npz')['X']
assert raw.shape==(640,909,6) and np.isfinite(raw).all()
assert f.shape==(640,44) and f.recording.nunique()==128
assert f.groupby('recording').size().eq(5).all() and f.n_samples.eq(909).all()
assert not f.isna().any().any()
assert len(a)==128 and a.n_troughs.eq(5).all() and a.length_ratio.eq(1).all()
p=pd.read_csv(verified/'cycle_predictions.csv');m=pd.read_csv(verified/'cycle_metrics.csv')
expected_models={'OLS','Ridge','Median','LinearSVR','RBFSVR','PLS','GPR',
                 'PolynomialRidge','RandomForest','MLP','LightGBM','BART','LSTM'}
assert set(p.model)==expected_models and set(m.model)==expected_models
assert len(m)==21*len(expected_models)
ids=['dataset','robot','series','recording','mass_g','nominal_level','cycle']
for scenario,fold,train_mask,test_mask,groups_kind in scenario_masks(f):
    train,test=f.loc[train_mask],f.loc[test_mask]
    assert not set(train.recording)&set(test.recording)
    if groups_kind=='mass':
        assert not set(train.nominal_level)&set(test.nominal_level)
    expected=set(map(tuple,test[ids].to_numpy()))
    observed=set(map(tuple,p[(p.scenario==scenario)&(p.fold==fold)&
                             (p.model=='RandomForest')][ids].to_numpy()))
    assert expected==observed,(scenario,fold)
for (scenario,fold),g in p.groupby(['scenario','fold']):
    assert set(g.model)==expected_models
    groups=[set(map(tuple,h[ids].to_numpy())) for _,h in g.groupby('model')]
    assert all(x==groups[0] for x in groups), (scenario,fold)
    if scenario.startswith('unseen_'):
        held={fold+1,fold+5,fold+9,fold+13}
        assert set(g.nominal_level)==held
    for model,h in g.groupby('model'):
        row=m[(m.scenario==scenario)&(m.fold==fold)&(m.model==model)].iloc[0]
        mae=np.mean(abs(h.prediction_g-h.mass_g))
        assert np.isclose(mae,row.MAE_g,atol=1e-8)
        if model=='BART':
            coverage=100*np.mean((h.mass_g>=h.interval_low_g)&(h.mass_g<=h.interval_high_g))
            width=np.mean(h.interval_high_g-h.interval_low_g)
            assert np.isclose(coverage,row.coverage_95_pct)
            assert np.isclose(width,row.interval_width_g)
r=pd.read_csv(verified/'recording_predictions.csv')
for (scenario,fold,model,recording),h in p.groupby(['scenario','fold','model','recording']):
    actual=r[(r.scenario==scenario)&(r.fold==fold)&(r.model==model)&(r.recording==recording)].prediction_g.iloc[0]
    assert np.isclose(actual,h.prediction_g.mean())
axis=pd.read_csv(verified/'axis_predictions.csv')
axis_metrics=pd.read_csv(verified/'axis_metrics.csv')
assert len(axis_metrics)==21*2*7
assert set(axis.axis_set)=={'All six','A1','A2','A3','A4','A5','A6'}
all_six=axis[axis.axis_set=='All six']
keys=['scenario','fold','model','recording','cycle']
baseline=p[p.model.isin(['RandomForest','LinearSVR'])][keys+['prediction_g']]
matched=baseline.merge(all_six[keys+['prediction_g']],on=keys,
                       suffixes=('_baseline','_ablation'),validate='one_to_one')
assert len(matched)==len(baseline)
assert np.max(abs(matched.prediction_g_baseline-matched.prediction_g_ablation))<1e-4
for (scenario,fold,model),g in axis.groupby(['scenario','fold','model']):
    assert set(g.axis_set)=={'All six','A1','A2','A3','A4','A5','A6'}
    reference=set(map(tuple,p[(p.scenario==scenario)&(p.fold==fold)&
                              (p.model==model)][ids].to_numpy()))
    for axis_set,h in g.groupby('axis_set'):
        assert set(map(tuple,h[ids].to_numpy()))==reference
        row=axis_metrics[(axis_metrics.scenario==scenario)&
                         (axis_metrics.fold==fold)&(axis_metrics.model==model)&
                         (axis_metrics.axis_set==axis_set)].iloc[0]
        assert np.isclose(np.mean(abs(h.prediction_g-h.mass_g)),row.MAE_g)
print('Verified archive, raw windows, 13-model and motor splits, aligned IDs, metrics, BART intervals and recording aggregation.')
