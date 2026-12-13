"""Build an editable defense presentation from verified results."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT=Path('report'); OUT=ROOT/'verified'; PLOT=ROOT/'plots'
cycle=pd.read_csv(OUT/'cycle_metrics.csv'); rec=pd.read_csv(OUT/'recording_metrics.csv')
range_df=pd.read_csv(OUT/'range_metrics.csv'); gpr=pd.read_csv(OUT/'gpr_optimized_metrics.csv')
rf_ci=pd.read_csv(OUT/'cluster_bootstrap.csv').set_index('model').loc['RandomForest']
stats=json.loads((OUT/'statistics.json').read_text())
axis=pd.read_csv(OUT/'axis_metrics.csv')
DARK=RGBColor(17,39,55); BLUE=RGBColor(35,104,144); ORANGE=RGBColor(207,106,56); MUTED=RGBColor(89,107,117); LIGHT=RGBColor(244,247,248)
prs=Presentation(); prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
blank=prs.slide_layouts[6]

def box(slide,x,y,w,h,fill=None,line=None):
 s=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
 s.fill.solid();s.fill.fore_color.rgb=fill or RGBColor(255,255,255)
 s.line.fill.background() if line is None else None
 return s

def txt(slide,text,x,y,w,h,size=18,color=DARK,bold=False,align=None):
 shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
 tf=shape.text_frame;tf.clear();tf.word_wrap=True;tf.margin_left=tf.margin_right=Inches(.01);tf.margin_top=tf.margin_bottom=Inches(.01)
 for i,line in enumerate(text.split('\n')):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name='Arial';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=color;p.space_after=Pt(5)
  if align:p.alignment=align
 return shape

def slide(title,source=None):
 s=prs.slides.add_slide(blank);s.background.fill.solid();s.background.fill.fore_color.rgb=RGBColor(255,255,255)
 txt(s,title,.6,.35,12.1,.7,29,DARK,True)
 box(s,.6,1.12,12.1,.035,BLUE)
 txt(s,str(len(prs.slides)).zfill(2),12.2,7.08,.45,.2,9,MUTED)
 if source:txt(s,source,.6,7.02,11.4,.29,8,MUTED)
 return s

def image_fit(s,path,x,y,w,h):
 from PIL import Image
 iw,ih=Image.open(path).size
 scale=min(w/iw,h/ih);aw=iw*scale;ah=ih*scale
 return s.shapes.add_picture(str(path),Inches(x+(w-aw)/2),Inches(y+(h-ah)/2),width=Inches(aw),height=Inches(ah))

def table(s,headers,rows,x,y,widths,row_h=.56,font=15):
 shp=s.shapes.add_table(len(rows)+1,len(headers),Inches(x),Inches(y),Inches(sum(widths)),Inches(row_h*(len(rows)+1)))
 tab=shp.table
 for i,w in enumerate(widths):tab.columns[i].width=Inches(w)
 for j,hdr in enumerate(headers):
  c=tab.cell(0,j);c.text=str(hdr);c.fill.solid();c.fill.fore_color.rgb=DARK
  for p in c.text_frame.paragraphs:p.font.name='Arial';p.font.size=Pt(font);p.font.bold=True;p.font.color.rgb=RGBColor(255,255,255)
 for i,row in enumerate(rows,1):
  for j,val in enumerate(row):
   c=tab.cell(i,j);c.text=str(val);c.fill.solid();c.fill.fore_color.rgb=RGBColor(248,250,251) if i%2 else RGBColor(235,241,244)
   for p in c.text_frame.paragraphs:p.font.name='Arial';p.font.size=Pt(font);p.font.color.rgb=DARK
 return shp

# Cover
s=prs.slides.add_slide(blank);s.background.fill.solid();s.background.fill.fore_color.rgb=DARK
photo=PLOT/'kuka_kr3_paper.jpg'; pic=s.shapes.add_picture(str(photo),Inches(7.4),Inches(0),height=Inches(7.5))
txt(s,'Sensorless payload\nestimation',.8,1.45,6.1,1.8,39,RGBColor(255,255,255),True)
txt(s,'KUKA KR3 R540 | six motor currents | two physical robots',.82,3.8,5.9,1,20,RGBColor(213,226,232))
box(s,.82,5.15,1.25,.06,ORANGE)
txt(s,'IDA final project · 13 December 2026',.82,5.42,5.7,.45,14,RGBColor(213,226,232))
txt(s,'Photo: Bátrla et al., Sensors 26(15), Fig. 3, CC BY 4.0',.82,7.04,6,.22,8,RGBColor(213,226,232))

s=slide('The load changes currents across the arm','Source: Bátrla et al. (2026), DOI 10.3390/s26154867; schematic from prior project')
image_fit(s,PLOT/'arm_schematic.png',.7,1.4,6.4,5.25)
txt(s,'A2 is the only commanded axis.\n\nThe controller keeps all six motors active. Gravity, joint coupling and friction shape the current signals.\n\nWe estimate mass in grams from the currents recorded during a repeatable motion.',7.25,1.75,5.2,4.7,20)

s=slide('Two questions require different test splits','Sources: Zenodo record 21456277; experiment protocol in this project')
txt(s,'128 recordings',.8,1.65,3,.5,26,BLUE,True);txt(s,'2 robots × 16 nominal masses × 4 series',.8,2.2,4.8,.7,18)
txt(s,'685,400 current samples',.8,3.25,5.1,.5,26,BLUE,True);txt(s,'Five A2 motions per recording; 12 ms sampling',.8,3.8,4.8,.75,18)
box(s,6.45,1.55,.04,4.55,RGBColor(208,219,225))
txt(s,'1  Known masses',7.0,1.65,5.1,.5,24,DARK,True);txt(s,'Train on earlier series; test on held-out series or robot.',7.0,2.25,5.1,1,18)
txt(s,'2  Unseen masses',7.0,3.75,5.1,.5,24,DARK,True);txt(s,'Exclude four nominal levels at a time from every relevant robot.',7.0,4.35,5.1,1,18)

s=slide('Five physical motions, five complete windows','Source: original Zenodo trace D1, 437 g; audit of all 128 recordings')
image_fit(s,PLOT/'cycles_D1_437.png',.65,1.35,12,4.3)
txt(s,'All 128 traces: five A2 troughs each, spaced 908–910 samples. Each selected window has 909 samples; the idle tail is excluded.',.8,5.72,11.7,.95,18)

s=slide('Known-mass results remain precise','Published MLP: Bátrla et al. Table 5. Our results: report/verified/cycle_metrics.csv')
rows=[['Published MLP','5.37','Source paper']]
rows += [[m, f'{cycle[(cycle.scenario=="mixed_source")&(cycle.model==m)].MAE_g.iloc[0]:.2f}', 'Same held-out cycles'] for m in ['MLP','RBFSVR','RandomForest','LightGBM','BART','LSTM']]
table(s,['Mixed-source model','Cycle MAE (g)','Basis'],rows,.85,1.55,[4.1,2.55,5.3],.66,17)

# Transfer chart
models=['RandomForest','MLP','RBFSVR'];sc=['mixed_source','transfer_R1_to_R2','transfer_R2_to_R1']
vals=np.array([[cycle[(cycle.scenario==z)&(cycle.model==m)].MAE_g.iloc[0] for z in sc] for m in models])
fig,ax=plt.subplots(figsize=(9,4));x=np.arange(3);colors=['#236890','#d57949','#7c8e9b']
for i,m in enumerate(models):ax.bar(x+(i-1)*.23,vals[i],.22,label=m,color=colors[i])
ax.set_yscale('log');ax.set_ylabel('Cycle MAE (g), log scale');ax.set_xticks(x,['Mixed test','R1 → R2','R2 → R1']);ax.legend(ncol=3,loc='upper left');fig.tight_layout();fig.savefig(OUT/'transfer_comparison.png',dpi=180);plt.close(fig)
s=slide('Direct transfer between robots fails','Source: report/verified/cycle_metrics.csv; log scale makes both small and large errors visible')
image_fit(s,OUT/'transfer_comparison.png',1,1.4,11.3,4.7)
txt(s,'A second physical unit shifts current patterns. A high R² across a 2.2 kg span can hide errors of hundreds of grams.',.95,6.2,11.3,.5,18)

s=slide('Unknown masses reverse the model ranking','Source: report/verified/cycle_metrics.csv; four nominal-mass holdout folds')
image_fit(s,OUT/'known_vs_unseen.png',.7,1.4,12,4.75)
txt(s,'Random Forest: 3.46 g on known levels, 74.12 g on unseen levels. Optimized GPR and Linear SVR: about 11.7 g on unseen mixed masses.',.9,6.1,11.6,.65,18)

s=slide('Added models on identical outer test splits','Source: report/verified/cycle_metrics.csv; unseen values average four folds')
new=cycle[cycle.model.isin(['LightGBM','BART','LSTM'])]
rows=[]
for model in ['LightGBM','BART','LSTM']:
 known=new[(new.model==model)&(new.scenario=='mixed_source')].MAE_g.iloc[0]
 unseen=new[(new.model==model)&(new.scenario=='unseen_mixed')].MAE_g.mean()
 rows.append([model,f'{known:.1f}',f'{unseen:.1f}'])
table(s,['Model','Known mass MAE (g)','Unseen mass MAE (g)'],rows,.8,1.6,[3.5,4.0,4.4],.82,18)
txt(s,'LightGBM uses train-only group tuning. BART fits 50 trees with posterior predictive intervals. LSTM trains for 60 epochs on complete motion windows.',.85,5.2,11.5,1.2,18)

s=slide('Each motor carries different information','Source: report/verified/axis_metrics.csv and axis_tests.csv')
image_fit(s,OUT/'axis_comparison.png',.7,1.3,12,4.7)
rf=axis[(axis.model=='RandomForest')&(axis.scenario=='mixed_source')].set_index('axis_set').MAE_g
txt(s,f'Known masses, Random Forest: A3 {rf["A3"]:.1f} g; A5 {rf["A5"]:.1f} g; all six {rf["All six"]:.1f} g. On unseen masses, the full signal set is more reliable.',.9,6.05,11.5,.75,17)

s=slide('Range edges are the hardest unknown masses','Source: report/verified/range_metrics.csv; 560 interpolation and 80 extrapolation cycles')
sel=range_df[(range_df.scope=='mixed')&(range_df.model.isin(['RandomForest','RBFSVR','LinearSVR','Median','GPR optimized']))]
piv=sel.pivot(index='model',columns='region',values='MAE_g')
order=['RandomForest','RBFSVR','LinearSVR','Median','GPR optimized']
rows=[[m,f'{piv.loc[m,"Interpolation"]:.1f}',f'{piv.loc[m,"Extrapolation"]:.1f}'] for m in order]
table(s,['Model','Inside range (g)','Outside range (g)'],rows,.85,1.55,[4,3.4,4.1],.66,17)
txt(s,'Tree predictions remain inside observed target regions. Linear and median models extend more smoothly beyond the training range.',.95,6.1,11.4,.7,17)

s=slide('Three model families answer different questions','Source: fitted models and report/verified metrics')
for x,title,body in [(0.8,'RBF SVR','Fits a smooth nonlinear relation from standardized currents. C and ε are tuned with grams scored after inverse scaling.'),(4.65,'PLS','Builds components that follow mass as well as current variance. Useful for correlated features; less accurate here.'),(8.5,'GPR','Fits a smooth function and an uncertainty model. Kernel tuning matters; intervals still need coverage checks.')]:
 txt(s,title,x,1.7,3.5,.55,23,BLUE,True)
 box(s,x,2.34,3.35,.025,RGBColor(200,214,220))
 txt(s,body,x,2.58,3.4,3.2,18)
txt(s,'PLS: 19.0 g on unseen mixed masses. Optimized GPR: 11.7 g; 95% interval coverage is only 87.5% in the known-mass mixed test.',.8,6.4,11.7,.55,16,MUTED)

s=slide('Statistical comparisons use recordings','Source: report/verified/cluster_bootstrap.csv and wilcoxon_recording_holm.csv')
txt(s,'160 cycle predictions come from 32 test recordings.',.85,1.55,11.6,.55,24,DARK,True)
txt(s,'We align models by recording ID and compare the mean of five predictions. Bootstrap resampling is stratified by robot; Wilcoxon tests use 32 paired recording errors and Holm correction.',.85,2.35,11.65,1.45,19)
txt(s,'Random Forest recording MAE: 2.98 g',.85,4.35,8.9,.55,24,BLUE,True)
txt(s,f'95% cluster bootstrap interval: {rf_ci.ci_low_g:.2f}–{rf_ci.ci_high_g:.2f} g. Its difference from RBF SVR is not significant after Holm correction.',.85,5.0,11.4,1.0,18)
txt(s,f'Friedman test across {rec[rec.scenario=="mixed_source"].model.nunique()} models: p = {stats["friedman_p"]:.3g}.',.85,5.9,11.4,.4,16,MUTED)
txt(s,'Only two robots were measured; statistical uncertainty across robot units is unknown.',.85,6.25,11.4,.55,16,ORANGE)

s=slide('Defense conclusion: calibrate for the intended task','Sources: verified experiments in this project; Bátrla et al. (2026)')
txt(s,'Known masses and robots',.85,1.45,5.6,.45,22,BLUE,True);txt(s,'Averaged cycle predictions reach 2.98 g MAE with Random Forest in the mixed test.',.85,2.05,5.45,1.15,19)
txt(s,'New masses',7.0,1.45,5.4,.45,22,BLUE,True);txt(s,'Optimized GPR and Linear SVR reach about 11.7 g cycle MAE in the mixed holdout.',7.0,2.05,5.2,1.15,19)
box(s,.85,3.6,11.6,.025,RGBColor(200,214,220))
txt(s,'Practical limits',.85,4.05,5.1,.45,22,DARK,True)
txt(s,'Collect calibration traces near the full mass range for each robot. Validate new trajectories and payload shapes before use.',.85,4.65,11.3,1.3,20)
txt(s,'Original data are available from Zenodo; predictions, metrics, figures and the report accompany this presentation.',.85,6.45,11.5,.4,14,MUTED)

prs.save(ROOT/'IDA_Final_Defense.pptx')
print('Saved',ROOT/'IDA_Final_Defense.pptx',len(prs.slides),'slides')
