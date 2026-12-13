"""Build the final English report from saved experiment outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('report'); out=root/'verified'
cycle=pd.read_csv(out/'cycle_metrics.csv'); recording=pd.read_csv(out/'recording_metrics.csv')
pred=pd.read_csv(out/'cycle_predictions.csv'); audit=pd.read_csv(root/'cycle_audit.csv')
pca=pd.read_csv(out/'pca.csv'); supp=pd.read_csv(out/'supplementary_metrics.csv')
boot=pd.read_csv(out/'cluster_bootstrap.csv'); pairs=pd.read_csv(out/'wilcoxon_recording_holm.csv')
gpr=pd.read_csv(out/'gpr_optimized_metrics.csv')
axis_scores=pd.read_csv(out/'axis_metrics.csv')
axis_tests=pd.read_csv(out/'axis_tests.csv')
statistics=json.loads((out/'statistics.json').read_text())


def table(df, decimals=2):
    z=df.copy()
    for col in z.select_dtypes(include='number'):
        z[col]=z[col].map(lambda v: f'{v:.{decimals}f}')
    headers=list(z.columns)
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in z.itertuples(index=False,name=None)])

repro=cycle[cycle.scenario.isin(['same_robot_R1','same_robot_R2','transfer_R1_to_R2','transfer_R2_to_R1','mixed_source'])]
repro_table=repro.pivot(index='model',columns='scenario',values='MAE_g').reset_index()
repro_table=repro_table[['model','same_robot_R1','same_robot_R2','mixed_source','transfer_R1_to_R2','transfer_R2_to_R1']]
repro_table.columns=['Model','R1 D4','R2 D8','Mixed D4+D8','R1 → R2','R2 → R1']
unseen=cycle[cycle.scenario.isin(['unseen_R1','unseen_R2','unseen_mixed'])]
unseen_table=unseen.groupby(['model','scenario']).MAE_g.mean().unstack().reset_index()
unseen_table=unseen_table[['model','unseen_R1','unseen_R2','unseen_mixed']]
unseen_table.columns=['Model','R1','R2','Mixed']
optimized=gpr.groupby('scenario').MAE_g.mean()
unseen_table.loc[len(unseen_table)]=['GPR optimized',optimized['unseen_R1'],optimized['unseen_R2'],optimized['unseen_mixed']]
comparison=recording[recording.scenario=='mixed_source'][['model','MAE_g']].merge(cycle[cycle.scenario=='mixed_source'][['model','MAE_g']],on='model',suffixes=('_recording','_cycle'))
comparison=comparison[['model','MAE_g_cycle','MAE_g_recording']].sort_values('MAE_g_recording')
comparison.columns=['Model','Cycle MAE (g)','Five-cycle mean MAE (g)']
extended_names=['LightGBM','BART','LSTM']
extended_table=repro[repro.scenario=='mixed_source'][['model','MAE_g']]
extended_table=extended_table[extended_table.model.isin(extended_names)].merge(
    unseen_table[unseen_table.Model.isin(extended_names)][['Model','Mixed']],
    left_on='model',right_on='Model')
extended_table=extended_table[['model','MAE_g','Mixed']]
extended_table.columns=['Model','Known mass MAE (g)','Unseen mass MAE (g)']
axis_table=axis_scores[axis_scores.scenario.isin(['mixed_source','unseen_mixed'])]
axis_table=axis_table.groupby(['model','axis_set','scenario']).MAE_g.mean().unstack().reset_index()
axis_table=axis_table[['model','axis_set','mixed_source','unseen_mixed']]
axis_table.columns=['Model','Motor features','Known mass MAE (g)','Unseen mass MAE (g)']

ranges=[]
for scope in ['R1','R2','mixed']:
    g=pred[pred.scenario=='unseen_'+scope].copy()
    g['range']=np.where(((g.fold==0)&(g.nominal_level==1))|((g.fold==3)&(g.nominal_level==16)),'Extrapolation','Interpolation')
    for (model,region),sub in g.groupby(['model','range']):
        ranges.append(dict(scope=scope,model=model,region=region,MAE_g=np.mean(abs(sub.prediction_g-sub.mass_g)),n_cycles=len(sub)))
range_df=pd.DataFrame(ranges)
opt_pred=pd.read_csv(out/'gpr_optimized_predictions.csv')
for scope in ['R1','R2','mixed']:
    g=opt_pred[opt_pred.scenario=='unseen_'+scope].copy()
    g['range']=np.where(((g.fold==0)&(g.nominal_level==1))|((g.fold==3)&(g.nominal_level==16)),'Extrapolation','Interpolation')
    for region,sub in g.groupby('range'):
        ranges.append(dict(scope=scope,model='GPR optimized',region=region,MAE_g=np.mean(abs(sub.prediction_g-sub.mass_g)),n_cycles=len(sub)))
range_df=pd.DataFrame(ranges)
range_df['MAE_g']=range_df['MAE_g'].round(8)
range_df.to_csv(out/'range_metrics.csv',index=False)
selected=range_df[(range_df.scope=='mixed')&range_df.model.isin(['RandomForest','RBFSVR','LinearSVR','Median','GPR optimized'])]
range_table=selected.pivot(index='model',columns='region',values='MAE_g').reset_index()
range_table.columns=['Model','Extrapolation','Interpolation']

fig,ax=plt.subplots(figsize=(8,4.2))
models=['RandomForest','RBFSVR','LinearSVR','Median','GPR optimized']
known=[float(repro[(repro.scenario=='mixed_source')&(repro.model==m)].MAE_g.iloc[0]) if m!='GPR optimized' else float(gpr[gpr.scenario=='mixed_source'].MAE_g.iloc[0]) for m in models]
unknown=[float(unseen_table[unseen_table.Model==m]['Mixed'].iloc[0]) for m in models]
x=np.arange(len(models));ax.bar(x-.18,known,.36,label='Known mass levels',color='#2a6f97');ax.bar(x+.18,unknown,.36,label='Unseen mass levels',color='#d57949')
ax.set_xticks(x,models,rotation=15,ha='right');ax.set_ylabel('Cycle MAE (g)');ax.set_title('Mixed-source: known versus unseen masses');ax.legend();fig.tight_layout();fig.savefig(out/'known_vs_unseen.png',dpi=180);plt.close(fig)

fig,ax=plt.subplots(figsize=(7,4))
x=np.arange(len(extended_names))
ax.bar(x-.18,extended_table['Known mass MAE (g)'],.36,label='Known masses',color='#2a6f97')
ax.bar(x+.18,extended_table['Unseen mass MAE (g)'],.36,label='Unseen masses',color='#d57949')
ax.set_xticks(x,extended_names);ax.set_ylabel('Cycle MAE (g)')
ax.set_title('Additional models: identical mixed-source splits');ax.legend()
fig.tight_layout();fig.savefig(out/'extended_comparison.png',dpi=180);plt.close(fig)

kaiser=int((pca.eigenvalue>1).sum());broken=int((pca.variance_ratio>pca.broken_stick).sum());cum4=float(pca.variance_ratio.iloc[:4].sum())
span=(audit.unused_tail.min(),audit.unused_tail.max())
rf_ci=boot[boot.model=='RandomForest'].iloc[0]
lines=[]
def add(*items): lines.extend(items)
add('# Sensorless payload estimation from KUKA motor currents','',
    'Final project report | 13 December 2026','',
    '## 1. Research question and physical setup','',
    'Can six internal motor-current signals estimate the mass carried by a KUKA KR3 R540? The robot repeats an A2 lift-like movement from −75° to −120° and back. A2 is commanded to move; the other motors remain active and compensate for coupled dynamics. The current traces therefore encode both load and robot-specific calibration. The goal is continuous mass estimation, not classification among 16 labels. [Bátrla et al. (2026)](https://doi.org/10.3390/s26154867) describe the setup and published experiment.','',
    '![A KUKA KR3 R540 from the source study](plots/kuka_kr3_paper.jpg)','',
    'Figure 1. One of the study robots. Source: Bátrla et al., Sensors 26(15), Figure 3, CC BY 4.0.','',
    '## 2. Data and feature construction','',
    'The official [Zenodo archive](https://zenodo.org/records/21456277) was downloaded and verified against MD5 `efe9394bf2579f380832eed6d501c614`. It contains 128 original CSV traces and 685,400 current samples: 16 nominal mass levels × 4 series × 2 physical robots. Each trace records five repeated A2 movements at a 12 ms sampling period. R1 uses D1–D4 and R2 uses D5–D8. The same nominal level differs by up to a few grams between robots. No current spikes were removed.','',
    'For every detected motion, we calculate mean, minimum, maximum, median, population standard deviation and mean squared current for each of A1–A6: 36 features. This produces 640 cycle rows, but only 128 independently recorded traces. The separate full-record analysis has 128 rows and the same 36 definitions.','',
    '### Segmentation audit','',
    'We find the negative A2 current troughs to locate repeated motions. Every one of the 128 traces has exactly five troughs with 908–910 samples between them. The 50-sample lead-in and median period yield five complete 909-sample windows per trace. There was **zero fallback**; unexpected traces raise an error. The unused tail is '+str(span[0])+'–'+str(span[1])+' samples of post-motion idle current. The A2 energy coefficient of variation across the five cycles has median '+f'{audit.a2_energy_cv.median()*100:.2f}'+'%. These same cycle boundaries are used for features and stability analysis.','',
    '![Verified A2 boundaries](plots/cycles_D1_437.png)','',
    'Figure 2. Real D1 trace, 437 g. Dashed lines mark motion boundaries; the flat tail is excluded.','',
    '### Correlation and dimension','',
    f'PCA was fit only to the six-series mixed training subset after standardizing its 36 features. The first four components explain {cum4*100:.1f}% of variance; Kaiser retains {kaiser} and Broken Stick retains {broken}. This describes redundancy, not predictive sufficiency. A train-only eight-component Ridge model was weaker than the 36-feature RBF SVR in the mixed test (30.88 versus 5.09 g cycle MAE). The A2/A3/A5 Ridge baseline scored 21.55 g. Correlated features can destabilize OLS coefficients and alter distance-based models; Ridge and PLS are explicit checks.','',
    '## 3. Experiment 1: published scenarios with known masses','',
    'All models use the same test cycle IDs within each scenario. Tabular model selection uses only training rows; inner splits group by dataset for known masses and nominal level for unseen masses. Scalers are fitted inside training folds, and target errors are scored in grams. SVR uses one consistent target scale during tuning and final training. All random seeds are 42. The MLP uses the study’s 512–512 architecture. Our motion segmentation and implementation differ from the source study, so this is a methodological reproduction rather than an exact numerical duplicate.','',
    table(repro_table),'',
    'Table 1. Test cycle MAE in grams. The source paper reports MLP MAE of 13.37 g (R1 D4), 2.60 g (R2 D8), 5.37 g (mixed) and 80.54 g (R1→R2). Our MLP gives 6.89 g in the mixed test. The paper selected its MLP architecture using D4 and D8, which limits a strictly independent test interpretation; our model selection stays inside the training portion. Different motion windows and model libraries also limit exact replication.','',
    'Cross-robot transfer is much worse in either direction. A high overall R² can coexist with a large bias across the 434–2609 g range, so MAE and bias are central. The table shows some linear models fail sharply under unit shift. This is evidence against deploying a model on another physical robot without calibration data.','',
    '### Combining five cycle predictions','',table(comparison),'',
    'Table 2. Mixed-source errors on 160 cycles versus the mean of five predictions for each of 32 test recordings. Five cycles improve precision but are not five independent physical experiments.','',
    '![Predicted versus actual mass](verified/predicted_vs_actual.png)','',
    '![Residuals versus mass](verified/residuals_vs_mass.png)','',
    '## 4. Experiment 2: masses absent from training','',
    'For each robot, nominal levels are ranked 1–16 and divided into four interleaved blocks: {1,5,9,13}, {2,6,10,14}, {3,7,11,15}, {4,8,12,16}. Each block is held out once. When both robots are pooled, the same nominal level is removed from both. No recording is split between train and test. Inner validation groups by nominal level, so tuning never sees the outer held-out masses. The values below are means of four equal-sized fold MAEs.','',
    table(unseen_table),'',
    'Table 3. Cycle MAE in grams on unseen masses. Optimized GPR uses a train-only marginal-likelihood fit of an RBF plus noise kernel; its values are reported separately from the fixed-kernel CV model.','',
    '![Known and unseen mass accuracy](verified/known_vs_unseen.png)','',
    'The main result is a ranking reversal. Random Forest is strongest on repeated known mass levels (3.46 g cycle MAE in mixed source), but rises to 74.12 g when masses are absent. Median regression, Linear SVR and optimized GPR reach about 12 g in the mixed unseen task. A tree ensemble predicts from observed target regions and cannot extend naturally beyond the training mass range. These results, especially the R2 folds, support that explanation rather than an assumption about algorithms.','',
    '### Interpolation versus extrapolation','',
    'Interpolation covers held-out levels inside the training range; extrapolation covers the lowest and highest level when absent.','',table(range_table),'',
    'Table 4. Mixed-source cycle MAE in grams. There are 560 interpolation cycles and 80 extrapolation cycles across the four folds. Even optimized GPR deteriorates at the range edges; its RBF prior eventually reverts away from training data. Linear and median models retain more stable extrapolation.','',
    '### Unseen mass and series together','',
    'The supplementary check holds out one mass block and one local series at the same time. It uses the intersection as test and excludes both groups from train. Its four-fold mean cycle MAEs are '+', '.join(f'{name} {cycle[(cycle.scenario=="unseen_mass_series")&(cycle.model==name)].MAE_g.mean():.1f} g' for name in ['Median','LinearSVR'])+'. Full crossed results are in `verified/cycle_metrics.csv` under `unseen_mass_series`. This is a harder robustness check with fewer training traces.','',
    '## 5. Additional models and sensitivity','',
    'PLS uses supervised latent components and was tested with 2, 4 and 8 components. Polynomial Ridge uses second-degree interactions with regularization. Neither beat the strongest simple models in the main mixed scenario. The full-record comparison is in `verified/supplementary_metrics.csv`; its 128-row training task is distinct from 640 cycle rows. For example, fixed-parameter RBF SVR scored 6.80 g on full-record features versus 5.09 g on cycles in mixed source. These are different estimands, not an increase in independent experiments.','',
    'The fixed-kernel GPR scored 6.10 g on known masses and 54.62 g on unseen mixed masses. Optimizing kernel amplitude, length scale and noise **only on training data** improved the latter to '+f'{optimized["unseen_mixed"]:.2f}'+' g. Its 95% Gaussian intervals covered '+f'{gpr[gpr.scenario=="mixed_source"].coverage_95.iloc[0]*100:.1f}'+'% of mixed test cycles, below the nominal 95%; their mean width was '+f'{gpr[gpr.scenario=="mixed_source"].mean_interval_width_g.iloc[0]:.1f}'+' g. These are conditional model intervals, not guaranteed calibrated intervals.','',
    '### Models adapted from the accompanying implementation','',
    'LightGBM uses training-only group cross-validation. BART retains 50 trees, two chains and 500 tuning plus 500 posterior draws per chain; its intervals include observation noise for a new mass estimate. LSTM retains two 64-unit recurrent layers and 60 epochs on evenly sampled points from each complete 909-sample motion, trained on Apple MPS. All three are evaluated on the same held-out recordings and mass blocks as the other models.','',
    table(extended_table),'',
    'Table 5. Cycle MAE in the mixed-source known-mass test and mean of four unseen-mass folds. Sequence and Bayesian fits use the same outer splits but their original fixed training settings.','',
    'LightGBM is competitive on known levels, but its unseen-level error remains much higher than that of the smooth linear and Gaussian models. LSTM performs less accurately on unseen levels and transfers poorly between physical robots. BART is less accurate in both pooled tests. These rankings describe these fixed training settings and two measured units.','',
    '![Additional model comparison](verified/extended_comparison.png)','',
    '### Information in each motor','',
    'The six statistics for each motor were fitted separately, then compared with all 36 features under the identical outer test splits. Random Forest and Linear SVR represent nonlinear and approximately linear responses. Every fit and tuning step uses training data only.','',
    table(axis_table),'',
    'Table 6. Cycle MAE on known masses and mean cycle MAE over four unseen-mass folds. Recording-level paired Wilcoxon tests against all six motors, with Holm correction across the six comparisons per model, are saved in `verified/axis_tests.csv`. These are predictive ablations, not causal estimates of motor contribution.','',
    'For Random Forest on known masses, A3 and A5 individually are close to all six, with Holm-adjusted p values '+f'{axis_tests[(axis_tests.model=="RandomForest")&(axis_tests.axis=="A3")].p_holm.iloc[0]:.3f}'+' and '+f'{axis_tests[(axis_tests.model=="RandomForest")&(axis_tests.axis=="A5")].p_holm.iloc[0]:.3f}'+'. On unseen masses, all six are better than any single motor for both model types. Linear SVR shows a significant known-mass loss for every single motor after correction. Motor information is therefore task and model dependent.','',
    '![Single motor versus all six](verified/axis_comparison.png)','',
    '## 6. Statistical comparison','',
    f'The mixed test has 160 cycles in 32 recordings, with 16 recordings per robot. Prediction files retain dataset, robot, series, recording, nominal level and cycle. Models are aligned by exact recording ID before comparison. A stratified cluster bootstrap resamples recordings within each robot, giving Random Forest a recording MAE of {rf_ci.MAE_g:.2f} g and a 95% interval [{rf_ci.ci_low_g:.2f}, {rf_ci.ci_high_g:.2f}] g. The global Friedman test on 32 recording errors for {recording[recording.scenario=="mixed_source"].model.nunique()} models gives p = {statistics["friedman_p"]:.3g}. Paired Wilcoxon tests use 32 recording errors and Holm adjustment over all {len(pairs)} pairs. Random Forest versus RBF SVR has adjusted p = '+f'{pairs[((pairs.model_a=="RBFSVR")&(pairs.model_b=="RandomForest"))|((pairs.model_b=="RBFSVR")&(pairs.model_a=="RandomForest"))].p_holm.iloc[0]:.3f}'+'; this dataset does not establish a significant difference for that pair after correction.','',
    'These intervals describe repeat recordings on these two robots; they cannot quantify variability across a wider robot population. Nominal levels repeat across robots with slightly different gram values, so the mass block, not exact gram equality, is the exclusion unit.','',
    '## 7. Defense conclusions and limitations','',
    '1. Current signals estimate payload precisely when the relevant masses and robot units are represented in training. In the mixed D4+D8 test, Random Forest yields 2.98 g recording MAE.','2. Continuous generalization is a different task. On unknown mixed masses, optimized GPR and Linear SVR are near 11.7 g cycle MAE; Random Forest reaches 74.1 g.','3. Extrapolation beyond the training range remains harder than interpolation. Collect calibration masses near the planned operating limits.','4. Direct transfer between physical robots is unreliable. At least some calibration data from each unit are needed.','5. The experiment has only two robots, one commanded A2 trajectory and 16 nominal levels. Results do not establish accuracy for other robot units, trajectories or payload geometries.','',
    '## Reproducibility and files','',
    'Install Python 3.12 and run `uv sync --extra extended`. Execute the scripts in order: `scripts/prepare_original_data.py`, `scripts/run_verified_study.py`, `scripts/run_gpr_optimized.py`, `scripts/run_supplementary.py`, `scripts/run_extended_models.py --models LightGBM BART LSTM --device mps`, `scripts/run_axis_ablation.py`, `scripts/verify_outputs.py`, `scripts/build_report.py`, and `scripts/build_presentation.py`. Prefix each Python command with `uv run --extra extended python`; for the fitting scripts also set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. On machines without Apple MPS use `--device cpu`. The first script downloads the original archive from Zenodo when absent and verifies its MD5.','',
    '### Sources','',
    '- Bátrla, A. et al. (2026), [Sensorless Payload Estimation in an Industrial Robot Using Internal Motor-Current Signals](https://doi.org/10.3390/s26154867), Sensors 26(15), 4867.','- Bátrla, A. et al. (2026), [Motor-Current Dataset for Cycle-Level Payload Estimation on Two KUKA KR3 Robots](https://zenodo.org/records/21456277), Zenodo, CC BY 4.0.','')
content='\n'.join(lines)
for filename,width in [('plots/kuka_kr3_paper.jpg','40%'),('plots/cycles_D1_437.png','85%'),
                       ('verified/predicted_vs_actual.png','55%'),('verified/residuals_vs_mass.png','68%'),
                       ('verified/known_vs_unseen.png','68%'),('verified/extended_comparison.png','65%'),
                       ('verified/axis_comparison.png','78%')]:
    content=content.replace(f']({filename})',f']({filename}){{width={width}}}')
(root/'final_report.md').write_text(content,encoding='utf-8')
print('Wrote report/final_report.md',len(lines),'lines')
