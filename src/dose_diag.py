import sys; sys.path.insert(0,'src')
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import load_dataset, get_dose_ok, reg_mask_from_meta
d=load_dataset('data/ds6_adm24_300.npz'); meta=d['meta']; drugs=meta['top_drugs']
ytr, oktr = d['y_reg_train'], get_dose_ok(d,'train')
yte, okte = d['y_reg_test'], get_dose_ok(d,'test')
reg_mask,_=reg_mask_from_meta(meta,0.1)
Rx=np.load('results/ds6adm300_full/test_preds_xgb.npz')['R']
rows=[]
for k,dr in enumerate(drugs):
    tr=ytr[oktr[:,k]==1,k]; m=okte[:,k]==1; t=yte[m,k]; p=Rx[m,k]
    if len(tr)<50 or m.sum()<20: continue
    vals,cnt=np.unique(np.round(tr,4),return_counts=True); o=np.argsort(-cnt)
    mode=vals[o[0]]; lv=vals[o[:8]]
    r2=1-((t-p)**2).sum()/((t-t.mean())**2).sum() if t.var()>0 else np.nan
    # R2 в лог-шкале и ранговая корреляция
    lt,lp=np.log(np.clip(t,1e-3,None)),np.log(np.clip(p,1e-3,None))
    r2log=1-((lt-lp)**2).sum()/((lt-lt.mean())**2).sum() if lt.var()>0 else np.nan
    rho=spearmanr(t,p).correlation if t.var()>0 and p.var()>0 else np.nan
    # точность «угадать стандартную дозу»: округляем прогноз к ближайшему из 8 частых уровней
    pr=lv[np.abs(p[:,None]-lv[None,:]).argmin(1)]
    acc=(np.abs(pr-t)<1e-3).mean(); acc_mode=(np.abs(t-mode)<1e-3).mean()
    # вклад 5% самых далёких от моды наблюдений в дисперсию
    dev=(t-t.mean())**2; top5=np.sort(dev)[-max(1,len(dev)//20):].sum()/dev.sum() if dev.sum()>0 else np.nan
    rows.append(dict(drug=dr,rank=k+1,in_metric=bool(reg_mask[k]),n_tr=len(tr),n_levels=len(vals),mode_share=cnt[o[0]]/len(tr),
        top3_share=cnt[o[:3]].sum()/len(tr),cv=meta['dose_info'][dr]['cv'],impute=meta['dose_info'][dr]['impute_share'],
        r2_xgb=r2,r2_log=r2log,spearman=rho,acc_xgb=acc,acc_mode=acc_mode,var_top5pct=top5))
df=pd.DataFrame(rows); df.to_csv('results/ds6_tune/dose_diag.csv',index=False)
m=df[df.in_metric]
pd.set_option('display.width',220)
print('препаратов в метрике:',len(m))
print(m[['n_levels','mode_share','top3_share','cv','r2_xgb','r2_log','spearman','acc_xgb','acc_mode','var_top5pct']].describe().round(3).loc[['mean','25%','50%','75%']])
print('\nR2 XGB по доле модальной дозы:')
print(m.groupby(pd.cut(m.mode_share,[0,.4,.6,.8,.9,1.01]))[['r2_xgb','spearman','acc_xgb','acc_mode','var_top5pct']].agg(['mean']).round(3).assign(n=m.groupby(pd.cut(m.mode_share,[0,.4,.6,.8,.9,1.01])).size()))
print('\nкорреляции с r2_xgb:', m[['mode_share','n_levels','cv','var_top5pct','n_tr']].corrwith(m.r2_xgb).round(2).to_dict())
print('\nисключены из метрики (CV<0.1):',(~df.in_metric).sum(), '| mode_share у них, медиана:',df[~df.in_metric].mode_share.median().round(3))
print('\nтоп-25 по частоте:'); print(df.head(25)[['drug','n_levels','mode_share','top3_share','cv','r2_xgb','r2_log','spearman','acc_xgb','acc_mode','var_top5pct']].round(2).to_string(index=False))
