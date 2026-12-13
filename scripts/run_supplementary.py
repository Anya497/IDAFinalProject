"""Full-record comparison, informative-axis baseline and PCA sensitivity."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from ida_payload.features import feature_columns

OUT=Path('report/verified')
cyc=pd.read_csv('report/features_verified.csv')
full=pd.read_csv('report/recording_features_verified.csv')
full['nominal_level']=full.groupby('robot').mass_g.transform(lambda x:x.rank(method='dense').astype(int))

def fit_predict(tr,te,cols,kind):
    if kind=='Ridge':
        est=Pipeline([('scale',StandardScaler()),('model',Ridge(alpha=10))])
    elif kind=='RBFSVR':
        est=TransformedTargetRegressor(regressor=Pipeline([('scale',StandardScaler()),('model',SVR(C=100,gamma=.01,epsilon=.01))]),transformer=StandardScaler())
    elif kind=='PCA_Ridge':
        est=Pipeline([('scale',StandardScaler()),('pca',PCA(n_components=8)),('model',Ridge(alpha=10))])
    else:
        raise ValueError(kind)
    est.fit(tr[cols],tr.mass_g)
    return est.predict(te[cols]).ravel()

rows=[]
for granularity,df in [('cycle',cyc),('recording',full)]:
    for scenario,trmask,temask in [
        ('mixed_source',df.dataset.isin(['D1','D2','D3','D5','D6','D7']),df.dataset.isin(['D4','D8'])),
        ('same_robot_R1',df.dataset.isin(['D1','D2','D3']),df.dataset.eq('D4')),
        ('same_robot_R2',df.dataset.isin(['D5','D6','D7']),df.dataset.eq('D8'))]:
        for model,cols in [('Ridge',feature_columns()),('RBFSVR',feature_columns()),('PCA_Ridge',feature_columns()),
                           ('A2_A3_A5_Ridge',[c for c in feature_columns() if c.startswith(('A2_','A3_','A5_'))])]:
            kind='Ridge' if model=='A2_A3_A5_Ridge' else model
            tr,te=df[trmask],df[temask]
            pred=fit_predict(tr,te,cols,kind)
            rows.append(dict(granularity=granularity,scenario=scenario,model=model,n_test=len(te),MAE_g=mean_absolute_error(te.mass_g,pred)))
    for scope,robots in [('R1',['R1']),('R2',['R2']),('mixed',['R1','R2'])]:
        for fold in range(4):
            levels={fold+1,fold+5,fold+9,fold+13}
            tr=df[df.robot.isin(robots)&~df.nominal_level.isin(levels)]
            te=df[df.robot.isin(robots)&df.nominal_level.isin(levels)]
            for model,cols in [('Ridge',feature_columns()),('RBFSVR',feature_columns()),('PCA_Ridge',feature_columns()),
                               ('A2_A3_A5_Ridge',[c for c in feature_columns() if c.startswith(('A2_','A3_','A5_'))])]:
                kind='Ridge' if model=='A2_A3_A5_Ridge' else model
                pred=fit_predict(tr,te,cols,kind)
                rows.append(dict(granularity=granularity,scenario='unseen_'+scope,fold=fold,model=model,n_test=len(te),MAE_g=mean_absolute_error(te.mass_g,pred)))
pd.DataFrame(rows).to_csv(OUT/'supplementary_metrics.csv',index=False)
print(pd.DataFrame(rows).groupby(['granularity','scenario','model']).MAE_g.mean().round(2).to_string())
