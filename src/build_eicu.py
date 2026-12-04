"""
eICU-CRD 2.0 -> датасет в формате конвейера MIMIC-IV (train_nn.py, train_xgb.py, train_levels*.py, tune_xgb.py).

    python src/build_eicu.py --out data/eicu_300.npz            # + data/eicu_300_agg.npz и data/eicu_300_levels.npz

Постановка (воспроизведение на независимых многоцентровых данных, 208 больниц США, 2014–2015):
  * единица наблюдения — пребывание в ОРИТ (patientunitstayid); момент прогноза t0 = поступление в ОРИТ + T0 минут;
  * метка — назначения (medication, не отменённые), начатые в [t0, t0 + 24 ч); препарат = код HICL (бренд и
    дженерик совпадают); целевые — N_DRUGS самых частых (по числу пребываний) без растворов, промывок, инсулина,
    вакцин (как в MIMIC);
  * доза — первое назначение в окне в основной паре «единица|путь» препарата; дозы без единицы не используются;
  * входы — только известное к t0 (offset < t0): демография, источник поступления, тип отделения, больница,
    диагноз поступления APACHE, admissionDx / pastHistory / allergy / admissionDrug, внесённые до t0 (с --doc-lag —
    внесённые когда угодно: анализ чувствительности, эти таблицы описывают состояние ДО поступления), анализы
    за 24 ч до t0, витальные показатели [0, t0), назначения и инфузии, начатые до t0 (pre_rx_X — аналог заказов
    в приёмном отделении MIMIC), процедуры до t0; APACHE-показатели первых суток НЕ используются (утечка);
  * история — прошлые пребывания в ОРИТ того же пациента, которые точно были раньше: в той же госпитализации с
    меньшим unitvisitnumber или в госпитализации с более ранним годом выписки (порядок госпитализаций одного года
    в eICU неизвестен); prior_rx_X / prior_dose_X — самое свежее такое пребывание; таблица истории (hist_*) — до 5;
  * список лекарств при поступлении (admissionDrug) записывается в note_rx_X / note_dose_X — роль «списка
    выписки» в MIMIC (для --note-prior; доза указана редко).
Разбиение: --split patient (uniquepid, 20% в тест) | hospital (20% больниц целиком в тест).
Словари частых кодов и все статистики — только по обучающей части.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_dataset import finalize_doses, impute_and_clip          # noqa: E402
from common import save_dataset                                    # noqa: E402

E = os.path.expanduser("~/physionet.org/files/eicu-crd/2.0")
CACHE = os.path.expanduser("~/mimic_cache")
EXCLUDE = re.compile(r"sodium chloride|\bnacl\b|\bns\b|normal saline|dextrose|\bd5|\bd10|lactated|ringer|sterile water|"
                     r"\bwater\b|flush|insulin|vaccin|plasma-?lyte|\bpyxis\b", re.I)
_DOSE = re.compile(r"^\s*(\d+(?:\.\d+)?|\.\d+)\s*(?:-\s*(\d+(?:\.\d+)?))?\s*([a-z%][a-z/%]*)?", re.I)
_UNIT = {"mg": "mg", "mcg": "mcg", "microgram": "mcg", "g": "g", "gm": "g", "gram": "g", "ml": "ml", "meq": "meq",
         "unit": "unit", "units": "unit", "tab": "tab", "tabs": "tab", "tablet": "tab", "tablets": "tab", "cap": "cap",
         "caps": "cap", "capsule": "cap", "puff": "puff", "puffs": "puff", "each": "each", "ea": "each", "drop": "drop",
         "drops": "drop", "patch": "patch", "application": "appl", "appl": "appl", "spray": "spray", "sprays": "spray",
         "mmol": "mmol", "mg/kg": "mg/kg", "mcg/kg": "mcg/kg", "units/kg": "unit/kg", "ml/hr": "ml/hr",
         "mg/hr": "mg/hr", "mcg/hr": "mcg/hr", "units/hr": "unit/hr", "mcg/kg/min": "mcg/kg/min", "neb": "neb",
         "vial": "vial", "packet": "packet", "supp": "supp", "suppository": "supp", "lozenge": "loz", "%": "%"}
_ROUTES = [("IV", r"\biv|intraven|ivpb|central|peripheral|\bivp\b"), ("ENTERAL", r"\bpo\b|oral|tube|\bng\b|\bog\b|peg|"
           r"enteral|gastric|\bgt\b|\bjt\b|by mouth"), ("SC", r"\bsc\b|subq|subcut|\bsq\b"), ("IM", r"\bim\b|intramusc"),
           ("IH", r"neb|inhal|\binh\b|aerosol|mdi"), ("SL", r"\bsl\b|subling"), ("PR", r"\bpr\b|\bre\b|rectal"),
           ("TOP", r"\btp\b|\btd\b|topical|transderm|skin|patch"), ("EYE", r"ophth|\beye|\bou\b|\bod\b|\bos\b"),
           ("NASAL", r"nasal|\bin\b|nostril")]


def read(name, **kw):
    return pd.read_csv(f"{E}/{name}.csv.gz", **kw)


def route_group(s):
    s = s.fillna("").str.lower()
    out = pd.Series("OTHER", index=s.index)
    for g, rx in reversed(_ROUTES):          # первые в списке важнее: перезаписывают
        out[s.str.contains(rx, regex=True)] = g
    return out


def parse_dose(s):
    """'25 mg' -> (25.0, 'mg', '25'); '5-10 mg' -> (5.0, 'mg', '5-10'); без единицы -> (nan, '', '')."""
    m = s.fillna("").str.extract(_DOSE)
    val = pd.to_numeric(m[0], errors="coerce")
    unit = m[2].fillna("").str.lower().map(lambda u: _UNIT.get(u, ""))
    tok = np.where(m[1].notna(), m[0].fillna("") + "-" + m[1].fillna(""), m[0].fillna(""))
    ok = unit != ""
    return val.where(ok), unit.where(ok, ""), pd.Series(np.where(ok, tok, ""), index=s.index)


def load_meds(stays):
    cache = f"{CACHE}/eicu_meds_v1.pkl"
    if os.path.exists(cache):
        m = pd.read_pickle(cache)
    else:
        m = read("medication", usecols=["patientunitstayid", "drugstartoffset", "drugordercancelled", "drugname",
                                        "drughiclseqno", "dosage", "routeadmin"])
        m = m[m["drugordercancelled"].fillna("No") != "Yes"].drop(columns="drugordercancelled")
        # препарат = HICL; где HICL нет — по самому частому HICL этого названия
        m["name"] = m["drugname"].fillna("").str.lower().str.replace(r"\s+\d.*$", "", regex=True).str.strip()
        name2h = (m.dropna(subset=["drughiclseqno"]).query("name != ''").groupby("name")["drughiclseqno"]
                  .agg(lambda x: x.value_counts().index[0]))
        miss = m["drughiclseqno"].isna()
        m.loc[miss, "drughiclseqno"] = m.loc[miss, "name"].map(name2h)
        m = m.dropna(subset=["drughiclseqno"])
        m["hicl"] = m["drughiclseqno"].astype("int64")
        m["dose"], m["unit"], m["tok"] = parse_dose(m["dosage"])
        m["route"] = route_group(m["routeadmin"])
        m = m[["patientunitstayid", "drugstartoffset", "hicl", "name", "dose", "unit", "tok", "route"]]
        m.to_pickle(cache)
    return m[m["patientunitstayid"].isin(stays)]


def history_order(pt):
    """Для каждого пребывания — до 5 прошлых (точно раньше), самые свежие первыми, и давность в днях."""
    pt = pt.copy()
    pt["u_admit"] = -pt["hospitaladmitoffset"]                       # минуты от поступления в больницу
    pt["u_disch"] = pt["u_admit"] + pt["unitdischargeoffset"]
    pt = pt.sort_values(["uniquepid", "hospitaldischargeyear", "patienthealthsystemstayid", "unitvisitnumber"])
    rows = pt["row"].values
    idx = np.full((len(pt), 5), -1, np.int64)
    gap = np.zeros((len(pt), 5), np.float32)
    uid, yr, hs, uv = (pt[c].values for c in ("uniquepid", "hospitaldischargeyear", "patienthealthsystemstayid",
                                               "unitvisitnumber"))
    ua, ud = pt["u_admit"].values, pt["u_disch"].values
    starts = np.r_[0, np.where(uid[1:] != uid[:-1])[0] + 1, len(pt)]
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a == 1:
            continue
        for j in range(a, b):
            prev = []
            for i in range(b - 1, a - 1, -1):
                if i == j:
                    continue
                same = hs[i] == hs[j]
                if (same and uv[i] < uv[j]) or (not same and yr[i] < yr[j]):
                    g = (ua[j] - ud[i]) / 1440.0 if same else 365.0 * (yr[j] - yr[i])
                    prev.append((g, i))
            prev = sorted(prev)[:5]
            for l, (g, i) in enumerate(prev):
                idx[rows[j], l], gap[rows[j], l] = rows[i], max(g, 0.0)
    return idx, gap


def top_vocab(s, train_keys, n):
    return s[s.index.isin(train_keys)].value_counts().head(n).index


def onehot(df, key, col, stays, train_keys, n, prefix):
    s = df.set_index(key)[col].dropna().astype(str).str.lower().str.strip()
    top = top_vocab(s, train_keys, n)
    s = s[s.isin(top)]
    B = pd.crosstab(s.index, s.values).clip(upper=1).reindex(index=stays, columns=top, fill_value=0)
    B.columns = [f"{prefix}{c}" for c in B.columns]
    return B.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/eicu_300.npz")
    ap.add_argument("--n-drugs", type=int, default=300)
    ap.add_argument("--min-stays", type=int, default=100, help="минимум пребываний с назначением препарата")
    ap.add_argument("--t0", type=int, default=60, help="момент прогноза, минут от поступления в ОРИТ")
    ap.add_argument("--split", choices=["patient", "hospital"], default="patient")
    ap.add_argument("--doc-lag", action="store_true",
                    help="admissionDx/pastHistory/allergy/admissionDrug — независимо от времени внесения")
    ap.add_argument("--min-coverage", type=float, default=0.5,
                    help="больницы, где назначения есть хотя бы у этой доли пребываний")
    a = ap.parse_args()
    t_start, T0 = time.time(), a.t0
    hi = T0 + 1440

    # ---------- когорта ----------
    pt = read("patient")
    hosp = read("hospital")
    age = pd.to_numeric(pt["age"].replace("> 89", "90"), errors="coerce")
    m_all = load_meds(set(pt["patientunitstayid"]))
    has_med = pt["patientunitstayid"].isin(set(m_all["patientunitstayid"]))
    cov = has_med.groupby(pt["hospitalid"]).mean()
    keep = (pt["hospitalid"].isin(cov[cov >= a.min_coverage].index) & has_med & (age >= 18)
            & (pt["unitdischargeoffset"] > T0))
    print(f"[cohort] пребываний {len(pt)} -> больницы с назначениями (>= {a.min_coverage:.0%} пребываний): "
          f"{int((cov >= a.min_coverage).sum())}; взрослые, с назначениями, в ОРИТ дольше t0: {int(keep.sum())}")
    pt = pt[keep].reset_index(drop=True)
    pt["row"] = np.arange(len(pt))
    stays = pd.Index(pt["patientunitstayid"].values, name="stay")
    m = m_all[m_all["patientunitstayid"].isin(stays)]

    # ---------- целевые препараты ----------
    w = m[(m["drugstartoffset"] >= T0) & (m["drugstartoffset"] < hi)]
    hname = (m[m["name"] != ""].groupby("hicl")["name"].agg(lambda x: x.value_counts().index[0]))
    freq = w.groupby("hicl")["patientunitstayid"].nunique().sort_values(ascending=False)
    # eICU даёт название (drugname) лишь для 329 из 2103 кодов HICL; без названия нельзя исключить растворы и
    # описать препарат, поэтому цели — именованные коды (88.6% пар «пребывание — препарат») с >= min_stays случаев
    cand = [h for h in freq.index if h in hname.index and not EXCLUDE.search(hname[h]) and freq[h] >= a.min_stays]
    top_h = cand[:a.n_drugs]
    names, seen = [], set()
    for h in top_h:
        nm = hname[h]
        nm = nm if nm not in seen else f"{nm} [hicl {h}]"
        seen.add(nm)
        names.append(nm)
    col = {h: k for k, h in enumerate(top_h)}
    K = len(top_h)
    print(f"[targets] {K} препаратов; частота {freq[top_h[0]] / len(pt):.3f} .. {freq[top_h[-1]] / len(pt):.4f}")

    # ---------- метки и дозы ----------
    w = w[w["hicl"].isin(col)].copy()
    w["k"] = w["hicl"].map(col)
    w["r"] = w["patientunitstayid"].map(pd.Series(pt["row"].values, index=pt["patientunitstayid"].values))
    y = np.zeros((len(pt), K), np.float32)
    y[w["r"].values, w["k"].values] = 1
    w["ur"] = w["unit"] + "|" + w["route"]
    dom = (w[w["unit"] != ""].groupby("k")["ur"].agg(lambda x: x.value_counts().index[0]))
    dom_share = (w[w["unit"] != ""].groupby("k")["ur"].agg(lambda x: x.value_counts(normalize=True).iloc[0]))
    w["dom"] = w["k"].map(dom)
    first = w.groupby(["r", "k"])["drugstartoffset"].transform("min")
    fw = w[w["drugstartoffset"] == first]
    fdom = fw[fw["ur"] == fw["dom"]]
    agg = fdom.groupby(["r", "k"]).agg(dose=("dose", "median"), nu=("tok", "nunique"), tok=("tok", "first"))
    dose_mat = np.full((len(pt), K), np.nan, np.float32)
    rr, kk = (np.array(x) for x in zip(*agg.index))
    dose_mat[rr, kk] = agg["dose"].values
    dose_df = pd.DataFrame(dose_mat, index=stays)

    # ---------- разбиение ----------
    rng_seed = 42
    if a.split == "patient":
        grp = pt["uniquepid"].values
    else:
        grp = pt["hospitalid"].values
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=rng_seed)
    tr, te = next(gss.split(np.zeros(len(pt)), groups=grp))
    if a.split == "hospital":    # пациент не должен попасть в обе части
        te_p = set(pt["uniquepid"].values[te])
        tr = np.array([i for i in tr if pt["uniquepid"].values[i] not in te_p])
    trk = set(stays[tr])
    print(f"[split] {a.split}: train {len(tr)} пребываний / {pt['uniquepid'].iloc[tr].nunique()} пациентов, "
          f"test {len(te)} / {pt['uniquepid'].iloc[te].nunique()}")

    # ---------- признаки ----------
    B = []
    ph = pt.merge(hosp, on="hospitalid", how="left").set_index("patientunitstayid").reindex(stays)
    ph.index.name = "stay"
    num = pd.DataFrame(index=stays)
    num["age"] = pd.to_numeric(ph["age"].replace("> 89", "90"), errors="coerce").values
    num["height"] = ph["admissionheight"].where(ph["admissionheight"].between(100, 230))
    num["weight"] = ph["admissionweight"].where(ph["admissionweight"].between(25, 350))
    num["bmi"] = num["weight"] / (num["height"] / 100) ** 2
    num["hours_in_hospital_before_icu"] = (-ph["hospitaladmitoffset"]).clip(lower=0) / 60
    num["unit_visit_number"] = ph["unitvisitnumber"]
    num["unit_admit_hour"] = pd.to_numeric(ph["unitadmittime24"].astype(str).str[:2], errors="coerce")
    B.append(num)
    for c in ["gender", "ethnicity", "hospitaladmitsource", "unitadmitsource", "unittype", "unitstaytype",
              "numbedscategory", "teachingstatus", "region"]:
        B.append(onehot(ph.reset_index(), "stay", c, stays, trk, 15, f"{c}_"))
    B.append(onehot(ph.reset_index(), "stay", "hospitalid", stays, trk, 60, "hospital_"))
    B.append(onehot(ph.reset_index(), "stay", "apacheadmissiondx", stays, trk, 120, "apachedx_"))

    def before(df, off_col):
        return df if a.doc_lag else df[df[off_col] < T0]

    adx = before(read("admissionDx", usecols=["patientunitstayid", "admitdxenteredoffset", "admitdxpath"]),
                 "admitdxenteredoffset")
    B.append(onehot(adx, "patientunitstayid", "admitdxpath", stays, trk, 60, "admitdx_"))
    phx = before(read("pastHistory", usecols=["patientunitstayid", "pasthistoryenteredoffset", "pasthistorypath"]),
                 "pasthistoryenteredoffset")
    B.append(onehot(phx, "patientunitstayid", "pasthistorypath", stays, trk, 100, "pasthx_"))
    alg = before(read("allergy", usecols=["patientunitstayid", "allergyenteredoffset", "allergyname"]),
                 "allergyenteredoffset")
    B.append(pd.DataFrame({"n_allergies": alg.groupby("patientunitstayid").size()}).reindex(stays).fillna(0))

    # список лекарств при поступлении -> note_rx_X / note_dose_X
    ad = before(read("admissionDrug", usecols=["patientunitstayid", "drugenteredoffset", "drughiclseqno",
                                               "drugdosage", "drugunit"]), "drugenteredoffset")
    ad = ad[ad["patientunitstayid"].isin(stays)]
    nrx = np.zeros((len(pt), K), np.float32)
    nds = np.zeros((len(pt), K), np.float32)
    adk = ad[ad["drughiclseqno"].isin(col)].copy()
    adk["k"] = adk["drughiclseqno"].map(col)
    adk["r"] = adk["patientunitstayid"].map(pd.Series(pt["row"].values, index=pt["patientunitstayid"].values))
    nrx[adk["r"].values, adk["k"].values] = 1
    du = adk["drugunit"].fillna("").str.strip().str.lower().map(lambda u: _UNIT.get(u, ""))
    okd = (adk["drugdosage"] > 0) & (du.values == adk["k"].map(dom).fillna("|").str.split("|").str[0].values)
    nds[adk["r"].values[okd.values], adk["k"].values[okd.values]] = np.log1p(adk["drugdosage"].values[okd.values])
    B.append(pd.DataFrame(np.hstack([nrx, nds]), index=stays,
                          columns=[f"note_rx_{n}" for n in names] + [f"note_dose_{n}" for n in names]))
    B.append(pd.DataFrame({"admdrug_n": ad.groupby("patientunitstayid").size()}).reindex(stays).fillna(0))
    print(f"[features] список при поступлении: есть у {(nrx.sum(1) > 0).mean():.3f}, доз распознано {int((nds > 0).sum())}")

    # анализы за 24 ч до t0: последнее значение
    lab = read("lab", usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"])
    lab = lab[lab["patientunitstayid"].isin(stays) & (lab["labresultoffset"] < T0) & (lab["labresultoffset"] >= T0 - 1440)]
    lab = lab.dropna(subset=["labresult"])
    top_lab = top_vocab(lab.set_index("patientunitstayid")["labname"], trk, 50)
    lab = lab[lab["labname"].isin(top_lab)].sort_values("labresultoffset")
    L = lab.groupby(["patientunitstayid", "labname"])["labresult"].last().unstack().reindex(index=stays, columns=top_lab)
    L.columns = [f"lab_{c}" for c in L.columns]
    L["lab_n"] = lab.groupby("patientunitstayid").size().reindex(stays).fillna(0)
    B.append(L)
    del lab

    # витальные [0, t0)
    vit = []
    for ch in read("vitalPeriodic", usecols=["patientunitstayid", "observationoffset", "temperature", "sao2",
                                             "heartrate", "respiration", "systemicsystolic", "systemicdiastolic",
                                             "systemicmean"], chunksize=5_000_000):
        vit.append(ch[(ch["observationoffset"] < T0) & (ch["observationoffset"] >= -60)])
    vit = pd.concat(vit)
    vit = vit[vit["patientunitstayid"].isin(stays)].drop(columns="observationoffset")
    V = vit.groupby("patientunitstayid").agg(["mean", "min", "max"])
    V.columns = [f"vital_{c}_{s}" for c, s in V.columns]
    V["vital_n"] = vit.groupby("patientunitstayid").size()
    B.append(V.reindex(stays))
    va = read("vitalAperiodic", usecols=["patientunitstayid", "observationoffset", "noninvasivesystolic",
                                        "noninvasivediastolic", "noninvasivemean"])
    va = va[va["patientunitstayid"].isin(stays) & (va["observationoffset"] < T0) & (va["observationoffset"] >= -60)]
    VA = va.drop(columns="observationoffset").groupby("patientunitstayid").agg(["mean", "min", "max"])
    VA.columns = [f"nibp_{c}_{s}" for c, s in VA.columns]
    B.append(VA.reindex(stays))
    del vit, va

    # назначения до t0 (включая начатые до ОРИТ) -> pre_rx_X; инфузии и процедуры до t0
    pre = m[(m["drugstartoffset"] < T0) & m["hicl"].isin(col)].copy()
    P = np.zeros((len(pt), K), np.float32)
    rmap = pd.Series(pt["row"].values, index=pt["patientunitstayid"].values)
    P[pre["patientunitstayid"].map(rmap).values, pre["hicl"].map(col).values] = 1
    B.append(pd.DataFrame(P, index=stays, columns=[f"pre_rx_{n}" for n in names]))
    B.append(pd.DataFrame({"pre_rx_n_all": m[m["drugstartoffset"] < T0].groupby("patientunitstayid").size()})
             .reindex(stays).fillna(0))
    inf = read("infusionDrug", usecols=["patientunitstayid", "infusionoffset", "drugname"])
    inf = inf[inf["patientunitstayid"].isin(stays) & (inf["infusionoffset"] < T0)]
    inf["drugname"] = inf["drugname"].str.lower().str.replace(r"\s*\(.*$", "", regex=True)
    B.append(onehot(inf, "patientunitstayid", "drugname", stays, trk, 25, "infusion_"))
    trt = read("treatment", usecols=["patientunitstayid", "treatmentoffset", "treatmentstring"])
    trt = trt[trt["patientunitstayid"].isin(stays) & (trt["treatmentoffset"] < T0)]
    B.append(onehot(trt, "patientunitstayid", "treatmentstring", stays, trk, 60, "treatment_"))

    # история прошлых пребываний
    hidx, hgap = history_order(pt)
    full = m[m["hicl"].isin(col)].copy()
    full["k"], full["r"] = full["hicl"].map(col), full["patientunitstayid"].map(rmap)
    full["ur"] = full["unit"] + "|" + full["route"]
    hrx = np.zeros((len(pt), K), np.uint8)
    hrx[full["r"].values, full["k"].values] = 1
    fd = full[full["ur"] == full["k"].map(dom)]
    md = fd.groupby(["r", "k"])["dose"].median()
    hdose = np.zeros((len(pt), K), np.float32)
    rr2, kk2 = (np.array(x) for x in zip(*md.index))
    hdose[rr2, kk2] = np.log1p(np.clip(md.values, 0, None))
    hdose = np.nan_to_num(hdose)
    dx = read("diagnosis", usecols=["patientunitstayid", "diagnosisstring"])
    dx = dx[dx["patientunitstayid"].isin(stays)]
    dx["code"] = dx["diagnosisstring"].str.lower().str.split("|").str[:3].str.join("|")
    top_dx = top_vocab(dx.set_index("patientunitstayid")["code"], trk, 200)
    dx = dx[dx["code"].isin(top_dx)]
    hdx = pd.crosstab(dx["patientunitstayid"], dx["code"]).clip(upper=1).reindex(index=stays, columns=top_dx,
                                                                                    fill_value=0).values.astype(np.uint8)
    hlos = np.log1p(np.clip(pt["unitdischargeoffset"].values / 1440.0, 0, None)).astype(np.float32)
    last = hidx[:, 0]
    has = last >= 0
    prx = np.zeros((len(pt), K), np.float32)
    pds = np.zeros((len(pt), K), np.float32)
    prx[has], pds[has] = hrx[last[has]], hdose[last[has]]
    B.append(pd.DataFrame(np.hstack([prx, pds]), index=stays,
                          columns=[f"prior_rx_{n}" for n in names] + [f"prior_dose_{n}" for n in names]))
    B.append(pd.DataFrame({"n_prev_stays": (hidx >= 0).sum(1), "prev_gap_days": np.where(has, hgap[:, 0], np.nan)},
                          index=stays))
    print(f"[history] пребываний с прошлыми: {has.mean():.3f}; в среднем прошлых (до 5): {(hidx >= 0).sum(1).mean():.2f}")
    # сводки истории для деревьев (как --hist-agg в MIMIC)
    n_ = np.zeros((len(pt), K), np.float32)
    rec = np.full((len(pt), K), np.log1p(3650.0), np.float32)
    sd_ = np.zeros((len(pt), K), np.float32)
    for l in range(4, -1, -1):
        hv = hidx[:, l] >= 0
        r_, d_ = hrx[hidx[hv, l]].astype(np.float32), hdose[hidx[hv, l]]
        n_[hv] += r_
        sd_[hv] += d_ * r_
        rec[hv] = np.where(r_ > 0, np.log1p(hgap[hv, l])[:, None], rec[hv])
    AGG = pd.DataFrame(np.hstack([n_, rec, sd_ / np.maximum(n_, 1)]), index=stays,
                       columns=[f"hist_n_{n}" for n in names] + [f"hist_recency_{n}" for n in names]
                       + [f"hist_meandose_{n}" for n in names])

    groups_sizes = {}
    F = pd.concat(B, axis=1)
    F.columns = [str(c) for c in F.columns]
    F = F.loc[:, ~F.columns.duplicated()]
    print(f"[features] до импутации: {F.shape[1]}")

    def finish(F):
        F = impute_and_clip(F.astype(np.float32), tr)
        X = np.nan_to_num(StandardScaler().fit(F.values[tr]).transform(F.values)).astype(np.float32)
        return F, X

    F1, X1 = finish(F)
    y_reg, dose_ok, dose_info = finalize_doses(dose_df, y, tr)
    groups = pd.factorize(pt["uniquepid"])[0].astype(np.int64)
    sid = stays.values.astype(np.int64)
    arrays = dict(X_train=X1[tr], X_test=X1[te], y_class_train=y[tr], y_class_test=y[te],
                  y_reg_train=y_reg[tr], y_reg_test=y_reg[te], dose_ok_train=dose_ok[tr], dose_ok_test=dose_ok[te],
                  groups_train=groups[tr], groups_test=groups[te], hadm_train=sid[tr], hadm_test=sid[te],
                  hadm_all=sid, hist_rx=hrx, hist_dose=hdose.astype(np.float16), hist_dx=hdx, hist_los=hlos,
                  hist_idx_train=hidx[tr], hist_idx_test=hidx[te], hist_gap_train=hgap[tr], hist_gap_test=hgap[te])
    meta = dict(top_drugs=names, top_hicl=[int(h) for h in top_h], feature_names=list(F1.columns),
                feature_groups=groups_sizes,
                dominant_unit={names[k]: (dom.get(k, "?|OTHER").split("|")[0] + "|" + dom.get(k, "?|OTHER").split("|")[1])
                               for k in range(K)},
                dominant_unit_share={names[k]: float(dom_share.get(k, np.nan)) for k in range(K)},
                dose_info=dict(zip(names, dose_info)), n_features=int(X1.shape[1]), n_classes=K,
                n_admissions=len(pt), n_train_subjects=int(len(np.unique(groups[tr]))),
                n_test_subjects=int(len(np.unique(groups[te]))), source="eICU-CRD 2.0", t0_minutes=T0,
                split=a.split, doc_lag=a.doc_lag, hist_dx_codes=list(top_dx),
                note_meaning="note_rx_X / note_dose_X = admissionDrug (список лекарств при поступлении)")
    save_dataset(a.out, arrays, meta)
    print(f"OK: {a.out} | {X1.shape[1]} признаков, {K} препаратов, {len(pt)} пребываний | "
          f"препаратов на пребывание {y.sum(1).mean():.2f}; доза наблюдена у {dose_ok.sum() / y.sum():.3f} пар")

    F2, X2 = finish(pd.concat([F, AGG], axis=1))
    out2 = a.out.replace(".npz", "_agg.npz")
    save_dataset(out2, dict(arrays, X_train=X2[tr], X_test=X2[te]), dict(meta, feature_names=list(F2.columns),
                                                                         n_features=int(X2.shape[1])))
    print(f"OK: {out2} | {X2.shape[1]} признаков (+ сводки истории для деревьев)")

    # уровни дозы (как build_dose_levels.py): первая запись дозы как есть, неоднозначные пары исключены
    N_TOP, MAX_AMBIG, MAX_MODE, MIN_OBS = 3, 0.15, 0.90, 200
    ag = agg.reset_index()
    ag = ag[ag["tok"] != ""]
    ag["ambig"] = ag["nu"] > 1
    is_tr = np.zeros(len(pt), bool)
    is_tr[tr] = True
    pos_tr = pd.Series(np.arange(len(tr)), index=tr)
    pos_te = pd.Series(np.arange(len(te)), index=te)
    lvl = {"train": np.full((len(tr), K), -1, np.int8), "test": np.full((len(te), K), -1, np.int8)}
    info = {}
    for k, x in ag.groupby("k"):
        xt = x[is_tr[x["r"].values]]
        clean = xt[~xt["ambig"]]
        vc = clean["tok"].value_counts()
        levels = list(vc.index[:N_TOP])
        cls = {t: i for i, t in enumerate(levels)}
        for split, pos in (("train", pos_tr), ("test", pos_te)):
            s = x[x["r"].isin(pos.index) & ~x["ambig"]]
            lvl[split][pos[s["r"]].values, k] = s["tok"].map(cls).fillna(N_TOP).astype(np.int8).values
        n = len(clean)
        mode = float(vc.iloc[0] / n) if n else float("nan")
        amb = float(xt["ambig"].mean()) if len(xt) else float("nan")
        info[names[k]] = dict(levels=levels, shares=[round(float(c / n), 4) for c in vc.iloc[:N_TOP]] if n else [],
                              n_levels=int(len(vc)), n_train=int(n), mode_share=mode, ambig_share=amb,
                              unit_route=meta["dominant_unit"][names[k]],
                              in_metric=bool(n >= MIN_OBS and amb <= MAX_AMBIG and mode <= MAX_MODE))
    for nm in names:
        info.setdefault(nm, dict(levels=[], shares=[], n_levels=0, n_train=0, mode_share=float("nan"),
                                 ambig_share=float("nan"), unit_route=None, in_metric=False))
    out3 = a.out.replace(".npz", "_levels.npz")
    np.savez_compressed(out3, lvl_train=lvl["train"], lvl_test=lvl["test"],
                        meta_json=json.dumps(dict(n_top=N_TOP, drugs=names, info=info), ensure_ascii=False))
    print(f"OK: {out3} | препаратов в метрике уровней: {sum(v['in_metric'] for v in info.values())} | "
          f"{(time.time() - t_start) / 60:.1f} мин")


if __name__ == "__main__":
    main()
