"""Reproducible cycle-level study with grouped validation and gram-scale scoring."""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern
from sklearn.linear_model import LinearRegression, Ridge, QuantileRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from ida_payload.features import feature_columns

OUT = Path('report/verified')
SEED = 42


def scaled(model, steps=None):
    sequence = [('scale', StandardScaler())]
    if steps:
        sequence.extend(steps)
    sequence.append(('model', model))
    return TransformedTargetRegressor(regressor=Pipeline(sequence), transformer=StandardScaler())


def specs():
    return {
        'OLS': (Pipeline([('scale',StandardScaler()),('model',LinearRegression())]), {}),
        'Ridge': (scaled(Ridge()), {'regressor__model__alpha':[0.1,10,100]}),
        'Median': (scaled(QuantileRegressor(quantile=.5,solver='highs')), {'regressor__model__alpha':[.001,.01]}),
        'LinearSVR': (scaled(SVR(kernel='linear')), {'regressor__model__C':[.1,1,10], 'regressor__model__epsilon':[.01,.05]}),
        'RBFSVR': (scaled(SVR(kernel='rbf')), {'regressor__model__C':[10,100,1000], 'regressor__model__gamma':['scale',.01], 'regressor__model__epsilon':[.01,.05]}),
        'PLS': (Pipeline([('scale',StandardScaler()),('model',PLSRegression(scale=False))]), {'model__n_components':[2,4,8]}),
        'GPR': (scaled(GaussianProcessRegressor(optimizer=None,alpha=.01,normalize_y=False,random_state=SEED)), {'regressor__model__kernel':[RBF(length_scale=3),Matern(length_scale=3,nu=1.5)]}),
        'PolynomialRidge': (scaled(Ridge(),[('poly',PolynomialFeatures(degree=2,include_bias=False))]), {'regressor__model__alpha':[10,100,1000]}),
        'RandomForest': (RandomForestRegressor(n_estimators=200,min_samples_leaf=2,n_jobs=1,random_state=SEED), {}),
        'MLP': (scaled(MLPRegressor(hidden_layer_sizes=(512,512),activation='relu',solver='adam',learning_rate_init=.001,max_iter=150,random_state=SEED,early_stopping=False,tol=0,n_iter_no_change=150)), {}),
    }


def metrics(y, pred):
    err = np.asarray(pred)-np.asarray(y)
    return dict(MAE_g=float(np.mean(abs(err))), RMSE_g=float(np.sqrt(np.mean(err**2))), R2=float(r2_score(y,pred)),
                within_15_pct=float(np.mean(abs(err)<=15)*100), within_50_pct=float(np.mean(abs(err)<=50)*100), bias_g=float(np.mean(err)))


def choose(estimator, grid, X, y, groups):
    if not grid:
        return clone(estimator), '{}'
    splits = GroupKFold(n_splits=min(3,len(np.unique(groups))))
    search = GridSearchCV(estimator,grid,cv=splits,scoring='neg_mean_absolute_error',n_jobs=1,refit=True,error_score='raise')
    search.fit(X,y,groups=groups)
    return search.best_estimator_, json.dumps({k:str(v) for k,v in search.best_params_.items()})


def run_one(df, scenario, fold, train_mask, test_mask, models, groups_kind):
    train, test = df.loc[train_mask], df.loc[test_mask]
    assert len(set(train.recording)&set(test.recording)) == 0
    if groups_kind == 'mass':
        assert len(set(train.nominal_level)&set(test.nominal_level)) == 0
    Xtr=train[feature_columns()].to_numpy(); ytr=train.mass_g.to_numpy()
    Xte=test[feature_columns()].to_numpy(); yte=test.mass_g.to_numpy()
    groups=train['dataset' if groups_kind=='dataset' else 'nominal_level'].to_numpy()
    ps=[]; ms=[]
    for name in models:
        estimator, grid = specs()[name]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fitted, params=choose(estimator,grid,Xtr,ytr,groups)
            if not grid:
                fitted.fit(Xtr,ytr)
            pred=np.asarray(fitted.predict(Xte)).ravel()
        base=test[['dataset','robot','series','recording','mass_g','nominal_level','cycle']].copy()
        base.insert(0,'scenario',scenario); base.insert(1,'fold',fold); base.insert(2,'model',name)
        base['prediction_g']=pred
        if name=='GPR':
            # Posterior standard deviation is conditional on the fitted kernel and noise scale.
            _, sd=fitted.regressor_.named_steps['model'].predict(fitted.regressor_.named_steps['scale'].transform(Xte),return_std=True)
            base['interval_low_g']=pred-1.96*sd*fitted.transformer_.scale_[0]
            base['interval_high_g']=pred+1.96*sd*fitted.transformer_.scale_[0]
        ps.append(base)
        ms.append(dict(scenario=scenario,fold=fold,model=name,n_train=len(train),n_test=len(test),params=params,**metrics(yte,pred)))
        print(scenario,fold,name,round(ms[-1]['MAE_g'],2),flush=True)
    return ps,ms


def analyze(predictions, scores, df):
    robot_scores=[]
    for (scenario,fold,model,robot),group in predictions.groupby(['scenario','fold','model','robot']):
        robot_scores.append(dict(scenario=scenario,fold=fold,model=model,robot=robot,
                                 n_cycles=len(group),**metrics(group.mass_g,group.prediction_g)))
    pd.DataFrame(robot_scores).to_csv(OUT/'robot_metrics.csv',index=False)
    rec=(predictions.groupby(['scenario','fold','model','dataset','robot','series','recording','mass_g','nominal_level'],as_index=False)
         .agg(prediction_g=('prediction_g','mean')))
    rec.to_csv(OUT/'recording_predictions.csv',index=False)
    rec_scores=[]
    for (scenario,fold,model),g in rec.groupby(['scenario','fold','model']):
        rec_scores.append(dict(scenario=scenario,fold=fold,model=model,n_test_recordings=len(g),**metrics(g.mass_g,g.prediction_g)))
    pd.DataFrame(rec_scores).to_csv(OUT/'recording_metrics.csv',index=False)
    mixed=rec[rec.scenario=='mixed_source']
    pivot=mixed.pivot(index=['dataset','robot','recording','mass_g'],columns='model',values='prediction_g')
    if pivot.isna().any().any() or len(pivot)!=32:
        raise ValueError('Models have unmatched test recording identifiers')
    truth=pivot.index.get_level_values('mass_g').to_numpy(float)
    errors=(pivot.to_numpy()-truth[:,None])
    rng=np.random.default_rng(SEED)
    boot=[]
    robot_values=pivot.index.get_level_values('robot').to_numpy()
    resamples=np.concatenate([rng.choice(np.flatnonzero(robot_values==robot),size=(2000,sum(robot_values==robot)),replace=True)
                              for robot in ['R1','R2']],axis=1)
    for j,name in enumerate(pivot.columns):
        vals=np.mean(np.abs(errors[resamples,j]),axis=1)
        boot.append(dict(model=name,MAE_g=float(np.mean(abs(errors[:,j]))),ci_low_g=float(np.quantile(vals,.025)),ci_high_g=float(np.quantile(vals,.975))))
    pd.DataFrame(boot).to_csv(OUT/'cluster_bootstrap.csv',index=False)
    pairs=[]
    for a in range(len(pivot.columns)):
        for b in range(a+1,len(pivot.columns)):
            x=np.abs(errors[:,a]);y=np.abs(errors[:,b])
            p=stats.wilcoxon(x,y).pvalue if not np.allclose(x,y) else 1.0
            pairs.append(dict(model_a=pivot.columns[a],model_b=pivot.columns[b],p_value=float(p),mae_difference_g=float(np.mean(x-y))))
    order=sorted(range(len(pairs)),key=lambda i:pairs[i]['p_value'])
    running=0
    for rank,i in enumerate(order):
        running=max(running,min(1,(len(pairs)-rank)*pairs[i]['p_value']))
        pairs[i]['p_holm']=running
    pd.DataFrame(pairs).to_csv(OUT/'wilcoxon_recording_holm.csv',index=False)
    stat,p=stats.friedmanchisquare(*[np.abs(errors[:,j]) for j in range(errors.shape[1])])
    (OUT/'statistics.json').write_text(json.dumps({'friedman_recording_statistic':float(stat),'friedman_p':float(p),'n_recordings':len(pivot),'n_robots':2},indent=2))
    # PCA and redundant-feature diagnostics fitted only on mixed-source training.
    tr=df[df.dataset.isin(['D1','D2','D3','D5','D6','D7'])]
    X=StandardScaler().fit_transform(tr[feature_columns()]); pca=PCA().fit(X)
    eig=pca.explained_variance_; n=len(eig); broken=np.array([sum(1/j for j in range(k,n+1))/n for k in range(1,n+1)])
    pd.DataFrame({'component':np.arange(1,n+1),'variance_ratio':pca.explained_variance_ratio_, 'eigenvalue':eig,
                  'broken_stick':broken}).to_csv(OUT/'pca.csv',index=False)
    # Plots
    best=mixed[mixed.model=='RBFSVR']
    fig,ax=plt.subplots(figsize=(5,5));ax.scatter(best.mass_g,best.prediction_g,s=18,alpha=.65)
    ax.plot([400,2700],[400,2700],color='black',ls='--');ax.set(xlabel='Actual mass (g)',ylabel='Predicted mass (g)',title='Mixed-source RBF SVR: recording estimates')
    fig.tight_layout();fig.savefig(OUT/'predicted_vs_actual.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));
    for name in ['RBFSVR','GPR','RandomForest']:
        g=rec[(rec.scenario=='mixed_source')&(rec.model==name)]
        ax.scatter(g.mass_g,g.prediction_g-g.mass_g,s=18,alpha=.7,label=name)
    ax.axhline(0,color='black',lw=1);ax.set(xlabel='Actual mass (g)',ylabel='Residual (g)',title='Mixed-source residuals');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'residuals_vs_mass.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));
    for name in ['RBFSVR','GPR','RandomForest']:
        g=rec[(rec.scenario=='mixed_source')&(rec.model==name)]
        ax.hist(g.prediction_g-g.mass_g,bins=16,alpha=.45,label=name)
    ax.set(xlabel='Prediction error (g)',ylabel='Recordings',title='Mixed-source error distribution');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'error_distribution.png',dpi=180);plt.close(fig)
    cov=predictions[(predictions.scenario=='mixed_source')&(predictions.model=='GPR')]
    coverage=float(np.mean((cov.mass_g>=cov.interval_low_g)&(cov.mass_g<=cov.interval_high_g)))
    (OUT/'gpr_coverage.json').write_text(json.dumps({'cycle_coverage_95':coverage,'n_cycles':len(cov)},indent=2))


def scenario_masks(df):
    known=[('same_robot_R1',['D1','D2','D3'],['D4']),
           ('same_robot_R2',['D5','D6','D7'],['D8']),
           ('transfer_R1_to_R2',['D1','D2','D3','D4'],['D5','D6','D7','D8']),
           ('transfer_R2_to_R1',['D5','D6','D7','D8'],['D1','D2','D3','D4']),
           ('mixed_source',['D1','D2','D3','D5','D6','D7'],['D4','D8'])]
    for name, train_ds, test_ds in known:
        yield name, 0, df.dataset.isin(train_ds), df.dataset.isin(test_ds), 'dataset'
    for scope, robots in [('R1',['R1']),('R2',['R2']),('mixed',['R1','R2'])]:
        subset=df.robot.isin(robots)
        for fold in range(4):
            levels={fold+1,fold+5,fold+9,fold+13}
            yield (f'unseen_{scope}',fold,subset&~df.nominal_level.isin(levels),
                   subset&df.nominal_level.isin(levels),'mass')
    local_series=(df.series-1)%4
    for fold in range(4):
        levels={fold+1,fold+5,fold+9,fold+13}
        yield ('unseen_mass_series',fold,
               (~df.nominal_level.isin(levels))&(local_series!=fold),
               df.nominal_level.isin(levels)&(local_series==fold),'mass')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv('report/features_verified.csv')
    assert len(df)==640 and df.recording.nunique()==128 and df.groupby('recording').size().eq(5).all()
    core=list(specs())
    ps=[];ms=[]
    for scenario,fold,train_mask,test_mask,groups_kind in scenario_masks(df):
        p,m=run_one(df,scenario,fold,train_mask,test_mask,core,groups_kind)
        ps+=p;ms+=m
    predictions=pd.concat(ps,ignore_index=True); scores=pd.DataFrame(ms)
    predictions.to_csv(OUT/'cycle_predictions.csv',index=False);scores.to_csv(OUT/'cycle_metrics.csv',index=False)
    analyze(predictions,scores,df)
    print('Saved',OUT,flush=True)

if __name__=='__main__':
    main()
