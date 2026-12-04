import os, re, sys, numpy as np, pandas as pd
sys.path.insert(0,'src')
top, presc, _ = pd.read_pickle(os.path.expanduser('~/mimic_cache/presc_v4_top300_f20_c800_d2ed2e76.pkl'))
print('строк назначений:', len(presc), '| колонки:', list(presc.columns))
def to_seconds(s):
    v = s.astype(object).where(s.notna(), "NaT").astype(str).to_numpy()
    try:
        t = v.astype("datetime64[s]")
    except ValueError:
        def one(x):
            try:
                return np.datetime64(x, "s")
            except ValueError:
                return np.datetime64("NaT")
        t = np.array([one(x) for x in v], dtype="datetime64[s]")
    out = t.astype("int64").astype("float64")
    out[np.isnat(t)] = np.nan
    return out
adm = pd.read_csv(os.path.expanduser('~/physionet.org/files/mimiciv/3.1/hosp/admissions.csv.gz'), usecols=['hadm_id','admittime'], dtype={'admittime': str})
adm = adm.drop_duplicates('hadm_id')
admit = pd.Series(to_seconds(adm['admittime']), index=adm['hadm_id'].values)
print('admissions ok', flush=True)
presc['t'] = to_seconds(presc['starttime'])
presc['h'] = (presc['t'] - presc['hadm_id'].map(admit)) / 3600
presc = presc[presc.h <= 24].copy()
print('время распознано:', presc.t.notna().mean().round(4), flush=True)
def parse(col):
    col = col.astype(object)
    num = pd.to_numeric(col, errors='coerce').astype('float64')
    rng = np.zeros(len(col), bool)
    vals = col.to_numpy()
    for i in np.where(num.isna().to_numpy() & col.notna().to_numpy())[0]:
        m = re.match(r"^\s*([\d.]+)\s*-\s*([\d.]+)\s*$", str(vals[i]))
        if m:
            try:
                num.iloc[i] = (float(m.group(1)) + float(m.group(2))) / 2; rng[i] = True
            except ValueError:
                pass
    return num, rng
presc['dose'], presc['is_range'] = parse(presc['dose_val_rx'])
print('дозы распознаны', flush=True)
r = presc['route'].astype(object).fillna('UNKNOWN').astype(str).str.upper().str.strip()
ENT = r"^(?:PO|NG|PO/NG|ORAL|PO OR|NG/|PR|SL|BUCCAL|G TUBE|J TUBE|ENTERAL)"
presc['route_g'] = np.select([r.str.contains(ENT, regex=True), r.str.contains(r"\bIV", regex=True),
    r.str.contains(r"^(?:SC|SUBCUT)", regex=True), r.str.contains(r"^IM\b", regex=True)], ['ENTERAL','IV','SC','IM'], default=r)
presc['ur'] = presc['dose_unit_rx'].astype(object).fillna('?').astype(str) + '|' + presc['route_g']
pos = presc[presc.dose.notna() & (presc.dose > 0)]
dom = pos.groupby('drug_norm')['ur'].agg(lambda x: x.mode().iloc[0])
presc['ok'] = presc.dose.notna() & (presc.dose > 0) & (presc.ur == presc.drug_norm.map(dom))
early = presc
print(f"назначений в первые 24 ч: {len(early)}; из них с дозой в основной единице и пути: {early.ok.mean():.3f}; "
      f"доза задана диапазоном (5-10): {early.is_range.mean():.3f}")
v = early[early.ok].sort_values('t')
g = v.groupby(['hadm_id','drug_norm'])
st = g['dose'].agg(n='size', nu='nunique', first='first')
print(f"пар (госпитализация, препарат): {len(st)}; с несколькими назначениями в 24 ч: {(st.n>1).mean():.3f}; "
      f"с разными дозами в 24 ч: {(st.nu>1).mean():.3f}")
# ничья в самый ранний момент времени
tmin = g['t'].transform('min')
at0 = v[v.t == tmin].groupby(['hadm_id','drug_norm'])['dose'].agg(n='size', nu='nunique', mn='min', mx='max')
print(f"в самый первый момент времени сразу несколько назначений: {(at0.n>1).mean():.3f}; из них с разными дозами "
      f"(первая доза выбирается произвольно): {(at0.nu>1).mean():.3f} всех пар")
# надёжность метки: первая доза против второго назначения той же госпитализации
v2 = v.assign(k=g.cumcount())
a = v2[v2.k==0].set_index(['hadm_id','drug_norm'])['dose']; b = v2[v2.k==1].set_index(['hadm_id','drug_norm'])['dose']
j = pd.concat([a.rename('d1'), b.rename('d2')], axis=1).dropna().reset_index()
med = v.groupby('drug_norm')['dose'].median(); cap = v.groupby('drug_norm')['dose'].quantile(0.99)
rows=[]
for dr, x in j.groupby('drug_norm'):
    if len(x) < 100: continue
    d1 = np.clip(x.d1, 0, cap[dr]); d2 = np.clip(x.d2, 0, cap[dr])
    if d1.var() == 0: continue
    rows.append(dict(drug=dr, n=len(x), same=(x.d1==x.d2).mean(), r2=1-((d1-d2)**2).sum()/((d1-d1.mean())**2).sum(),
                     corr=np.corrcoef(d1,d2)[0,1] if d2.var()>0 else np.nan))
rel = pd.DataFrame(rows).set_index('drug')
print(f"\nповторное назначение того же препарата в те же 24 ч (препаратов: {len(rel)}):")
print(f"  доза совпадает с первой: медиана по препаратам {rel.same.median():.3f} (25%: {rel.same.quantile(.25):.3f}, 75%: {rel.same.quantile(.75):.3f})")
print(f"  R2 «вторая доза как прогноз первой»: среднее {rel.r2.mean():.3f}, медиана {rel.r2.median():.3f}; корреляция: медиана {rel['corr'].median():.3f}")
rel.to_csv('results/ds6_tune/dose_reliability.csv')
# доля разных доз при ничьей по топ-препаратам
at0 = at0.reset_index(); tie = at0.groupby('drug_norm').apply(lambda x: (x.nu>1).mean())
print('\nпроизвольный выбор первой дозы (ничья по времени, дозы разные), худшие 15 препаратов:')
print(tie.sort_values(ascending=False).head(15).round(3).to_string())
print('\nпо 12 самым частым препаратам:'); print(tie.reindex(top[:12]).round(3).to_string())
ex = v[(v.drug_norm=='potassium chloride')].groupby('hadm_id').filter(lambda x: x.dose.nunique()>1).head(12)
print('\nпример, potassium chloride:'); print(ex[['hadm_id','t','dose_val_rx','dose_unit_rx','route','doses_per_24_hrs']].to_string(index=False))
