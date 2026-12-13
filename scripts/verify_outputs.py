"""Check saved results against the raw-data protocol and prediction identities."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

root=Path('report');verified=root/'verified'
assert hashlib.md5(Path('data/KUKA_payload_dataset.zip').read_bytes()).hexdigest()=='efe9394bf2579f380832eed6d501c614'
f=pd.read_csv(root/'features_verified.csv');a=pd.read_csv(root/'cycle_audit.csv')
assert f.shape==(640,44) and f.recording.nunique()==128
assert f.groupby('recording').size().eq(5).all() and f.n_samples.eq(909).all()
assert not f.isna().any().any()
assert len(a)==128 and a.n_troughs.eq(5).all() and a.length_ratio.eq(1).all()
p=pd.read_csv(verified/'cycle_predictions.csv');m=pd.read_csv(verified/'cycle_metrics.csv')
ids=['dataset','robot','series','recording','mass_g','nominal_level','cycle']
for (scenario,fold),g in p.groupby(['scenario','fold']):
    groups=[set(map(tuple,h[ids].to_numpy())) for _,h in g.groupby('model')]
    assert all(x==groups[0] for x in groups), (scenario,fold)
    if scenario.startswith('unseen_'):
        held={fold+1,fold+5,fold+9,fold+13}
        assert set(g.nominal_level)==held
    for model,h in g.groupby('model'):
        row=m[(m.scenario==scenario)&(m.fold==fold)&(m.model==model)].iloc[0]
        mae=np.mean(abs(h.prediction_g-h.mass_g))
        assert np.isclose(mae,row.MAE_g,atol=1e-8)
r=pd.read_csv(verified/'recording_predictions.csv')
for (scenario,fold,model,recording),h in p.groupby(['scenario','fold','model','recording']):
    actual=r[(r.scenario==scenario)&(r.fold==fold)&(r.model==model)&(r.recording==recording)].prediction_g.iloc[0]
    assert np.isclose(actual,h.prediction_g.mean())
print('Verified original archive, 128 traces, 640 cycles, 36 features, splits, aligned IDs, metrics and aggregation.')
