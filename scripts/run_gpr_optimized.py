"""Sensitivity check: train-only optimized GPR kernel and predictive intervals."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,WhiteKernel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ida_payload.features import feature_columns
from scripts.run_verified_study import metrics

df=pd.read_csv('report/features_verified.csv'); rows=[]; preds=[]
scenarios=[('mixed_source',0,df.dataset.isin(['D1','D2','D3','D5','D6','D7']),df.dataset.isin(['D4','D8']))]
for scope,robots in [('R1',['R1']),('R2',['R2']),('mixed',['R1','R2'])]:
 for fold in range(4):
  levels={fold+1,fold+5,fold+9,fold+13}
  subset=df.robot.isin(robots)
  scenarios.append(('unseen_'+scope,fold,subset&~df.nominal_level.isin(levels),subset&df.nominal_level.isin(levels)))
for scenario,fold,trmask,temask in scenarios:
 tr,te=df[trmask],df[temask]
 kernel=ConstantKernel(1,(.01,100))*RBF(3,(.1,100))+WhiteKernel(.01,(1e-5,1))
 gpr=GaussianProcessRegressor(kernel=kernel,alpha=.001,normalize_y=False,random_state=42,n_restarts_optimizer=0)
 model=TransformedTargetRegressor(regressor=Pipeline([('scale',StandardScaler()),('model',gpr)]),transformer=StandardScaler())
 model.fit(tr[feature_columns()],tr.mass_g)
 pred=model.predict(te[feature_columns()]).ravel()
 fitted=model.regressor_.named_steps['model']
 _,sd=fitted.predict(model.regressor_.named_steps['scale'].transform(te[feature_columns()]),return_std=True)
 sd*=model.transformer_.scale_[0]
 rows.append(dict(scenario=scenario,fold=fold,kernel=str(fitted.kernel_),n_test=len(te),**metrics(te.mass_g,pred),coverage_95=float(np.mean(abs(te.mass_g-pred)<=1.96*sd)),mean_interval_width_g=float(np.mean(3.92*sd))))
 base=te[['dataset','robot','series','recording','mass_g','nominal_level','cycle']].copy();base['scenario']=scenario;base['fold']=fold;base['prediction_g']=pred;preds.append(base)
 print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv('report/verified/gpr_optimized_metrics.csv',index=False)
pd.concat(preds).to_csv('report/verified/gpr_optimized_predictions.csv',index=False)
