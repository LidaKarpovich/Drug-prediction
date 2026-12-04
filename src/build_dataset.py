"""
Препроцессинг MIMIC-IV (hosp + ed) для DrugMoE — версия 4.

Две постановки задачи (--task):
  stay         как v2/v3: метка = препарат назначен хоть раз за ВСЮ госпитализацию, доза = медиана
               за госпитализацию, признаки до admit + 24 ч. Сравнимо с прошлыми прогонами.
  admission24  [рекомендуется] прогноз в момент поступления: признаки известны ДО admittime
               (приёмное отделение, история, анализы за сутки до поступления), метка = препарат
               назначен до admit + 24 ч (включая заказы, сделанные ещё в приёмном), доза = доза
               ПЕРВОГО такого назначения. Окно метки совпадает с горизонтом решения, поэтому
               в метке нет событий 2–5-го дня, которые по данным поступления предсказать нельзя.

В обеих постановках доза берётся только из назначений доминирующей пары «единица + путь введения»
(PO / IV / SC ...): фуросемид 20 мг IV и 40 мг PO — разные дозы, раньше они смешивались.

Запуск (из корня проекта):
    caffeinate -i python src/build_dataset.py --task admission24 2>&1 | tee data/ds4_adm24_build.log  # -> data/ds4_adm24.npz
    caffeinate -i python src/build_dataset.py --task stay        2>&1 | tee data/ds4_stay_build.log   # -> data/ds4_stay.npz
    caffeinate -i python src/build_dataset.py --task admission24 --n-drugs 50 --out data/ds5_adm24_50.npz \\
        2>&1 | tee data/ds5_adm24_50_build.log

Результат (numpy, без torch) читают train_nn.py и train_xgb.py.

Группы признаков (включаются в FEATURE_GROUPS; группа без нужного файла пропускается с сообщением):
  demographics  пол, возраст при поступлении, страховка, семейное положение, раса, язык      admissions, patients
  admission     тип и место поступления, время суток, часы в приёмном отделении,
                число прошлых госпитализаций, дней с прошлой выписки                       admissions
  prior_dx      диагнозы ПРОШЛЫХ госпитализаций (top-N кодов МКБ, 3 знака)                diagnoses_icd
  prior_rx      какие из K препаратов и в какой дозе получал в ПРОШЛЫХ госпитализациях     prescriptions
  services      профиль отделения при поступлении (MED, SURG, CMED, ORTHO, ...)            services
  omr           последние вес, ИМТ, рост, давление, eGFR ДО даты поступления               omr
  labs          первые значения анализов в окне [-6 ч, +24 ч] от поступления               labevents
  [новое] transfers  первое отделение, перевод в ICU в окне, число переводов, ICU в прошлом   transfers
  [новое] micro      какие посевы ВЗЯТЫ в окне (тип образца, число) — без результатов     microbiologyevents
  [новое] poe        немедикаментозные заказы врача в окне (типы и подтипы: визуализация,
                     консультации, диета, мониторинг...) — Medications и IV therapy исключены  poe
  [ED] ed_triage   триаж: витальные, боль, acuity, способ прибытия, слова жалобы (top-N)  ed/edstays, ed/triage
  [ED] ed_vitals   витальные в приёмном до среза: последние, min/max, число измерений   ed/vitalsign
  [ED] ed_medrecon ДОМАШНИЕ препараты (сверка при поступлении): совпадения с K целевыми,
                   терапевтические классы (top-N), число                                   ed/medrecon
  [ED] ed_pyxis    препараты, ВЫДАННЫЕ в приёмном до среза: совпадения с K целевыми, top-N  ed/pyxis
  [ED] ed_dx       диагнозы ED-визита (top-N кодов, 3 знака). Это коды биллинга ED-визита:
                   клинически известны к концу приёма, но кодируются задним числом — в статье
                   показать абляцию с FEATURE_GROUPS["ed_dx"]=False                         ed/diagnosis
  current_dx    диагнозы ТЕКУЩЕЙ госпитализации — УТЕЧКА (ставятся при выписке), выключено
  los           длительность госпитализации — УТЕЧКА, выключено

Об утечках (написать в статье):
  - labs, transfers, micro, poe: события первых суток (EVENT_WINDOW_HOURS) могут происходить уже после
    первого назначения препарата; это постановка «ранняя госпитализация», а не строго «момент поступления».
  - micro: используется только факт ВЗЯТИЯ образца и его тип (известны сразу), результаты посева
    (организм, чувствительность) не используются — они приходят через дни.
  - poe: заказы типа Medications и IV therapy исключены, иначе признак почти совпадает с меткой.
  - всё остальное известно на момент поступления или раньше.

Пропуски: для каждого признака с пропусками добавляется флаг <признак>__missing, сами пропуски
заполняются медианой train. Непрерывные признаки обрезаются по квантилям train 0.5%/99.5%.
Все статистики (медианы, квантили, StandardScaler, нормировка доз) считаются только по train.

Даты в pandas НЕ парсятся (на вашем окружении это вызывало segfault): строки дат переводятся
в секунды через numpy.datetime64.
"""

import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass

# ============================================================
# КОНФИГ
# ============================================================
MIMIC_DIR = os.path.expanduser("~/physionet.org/files/mimiciv/3.1/hosp")
# папка ed модуля MIMIC-IV-ED; None = найти автоматически (~/physionet.org/files/mimic-iv-ed/<версия>/ed)
ED_DIR = None
CACHE_DIR = os.path.expanduser("~/mimic_cache")

TASK = "admission24"           # "admission24" или "stay" (переопределяется --task)
TASK_CONFIG = {
    # окна признаков (часы от admittime), горизонт метки, доза
    "stay":        dict(lab_window=(-6, 24), event_window=(-6, 24), label_hi=None, dose_mode="median",
                        out="data/ds4_stay.npz"),
    "admission24": dict(lab_window=(-24, 0), event_window=(-24, 0), label_hi=24, dose_mode="first",
                        out="data/ds4_adm24.npz"),
}
OUT_PATH = TASK_CONFIG[TASK]["out"]
LABEL_HI_HOURS = TASK_CONFIG[TASK]["label_hi"]
DOSE_MODE = TASK_CONFIG[TASK]["dose_mode"]

FEATURE_GROUPS = dict(
    demographics=True,
    admission=True,
    prior_dx=True,
    prior_rx=True,
    services=True,
    omr=True,
    labs=True,
    transfers=True,
    micro=True,
    poe=True,
    ed_triage=True,
    ed_vitals=True,
    ed_medrecon=True,
    ed_pyxis=True,
    ed_dx=True,         # см. оговорку в шапке: показать абляцию
    current_dx=False,   # УТЕЧКА: только как верхняя граница
    los=False,          # УТЕЧКА
)

N_DRUGS = 20
PRIOR_DOSE_EXTRA = False   # --prior-dose-extra: признаки prior_firstdose_X, prior_lastdose_X
HIST_DOSES = {}            # заполняется в build_labels при PRIOR_DOSE_EXTRA
PRE_ADMIT = False          # --pre-admit: назначения до admittime -> признаки pre_rx_X, метка только [0, label_hi]
PRE_ADMIT_DF = {}          # заполняется в build_labels при PRE_ADMIT
HIST_AGG = False           # --hist-agg: сводки истории по препарату (число прошлых госпитализаций, давность, средняя доза)
EXPORT_HISTORY = False     # --export-history: последовательность прошлых госпитализаций для сети (hist_* в npz)
HIST_LEN, HIST_N_DX = 10, 200
HIST_META = {}
N_ICD_FEATURES = 50
MIN_DRUG_FREQ = 20
N_CANDIDATES = 300
CHUNKSIZE = 1_000_000          # prescriptions
LAB_CHUNKSIZE = 3_000_000      # labevents (~150 млн строк)
POE_CHUNKSIZE = 3_000_000      # poe (~50 млн строк)
LAB_WINDOW_HOURS = TASK_CONFIG[TASK]["lab_window"]      # окно анализов относительно admittime
EVENT_WINDOW_HOURS = TASK_CONFIG[TASK]["event_window"]  # окно для transfers / micro / poe / ED-событий
N_CHIEF_COMPLAINT = 40         # top-N слов жалобы при триаже
N_MED_CLASSES = 40             # top-N терапевтических классов домашних препаратов
N_PYXIS = 30                   # top-N препаратов, выданных в приёмном
N_ED_DX = 50                   # top-N кодов ED-диагнозов
OMR_MAX_DAYS = 365             # измерения из omr старше года не используются
N_CAREUNITS = 12               # top-N первых отделений (остальные -> OTHER)
N_MICRO_SPEC = 12              # top-N типов образцов
N_POE_SUBTYPES = 30            # top-N подтипов заказов
POE_EXCLUDE_TYPES = ("Medications", "IV therapy")
ICU_REGEX = r"ICU|Intensive Care|CCU|Coronary Care"
TEST_SIZE = 0.2
SEED = 42
TEMPORAL_TEST = None       # --temporal-test "2017 - 2019": тест — пациенты этой anchor_year_group (госпитализации
                           # не раньше начала периода), обучение — остальные пациенты, госпитализации до начала периода
VOCAB_HADM = None          # госпитализации обучающей части: словари частых кодов/слов строятся только по ним
VOCAB_STAYS = None         # то же для ED-визитов (stay_id)
DOSE_CLIP_Q = 0.99

EXCLUDE_REGEX = (
    r"flush|sodium chloride|nacl|saline|0\.9\s*%|dextrose|d5w|d5 |d10|"
    r"sterile water|water for|lactated|ringer|iso-osmotic|"
    r"insulin|senna|"
    r"^bag$|^vial$|^syringe$|^sw$|^ns$|"
    # с --n-drugs > 20 в топ попадают вакцины (доза постоянная, назначение по протоколу), растворы и
    # гепарин для промывки катетеров
    r"vaccin|influenza|pneumococcal|^lr$|^soln$|chlorhexidine|heparin (?:sodium|flush|lock)"
)
# разные названия одного препарата с той же единицей дозы -> одно имя
DRUG_ALIASES = {"aspirin ec": "aspirin"}
EXCLUDE_PATTERN = re.compile(EXCLUDE_REGEX, flags=re.IGNORECASE)

# itemid анализов MIMIC-IV (hosp/labevents); названия сверяются с d_labitems при запуске
LAB_ITEMS = {
    50971: "potassium", 50960: "magnesium", 50912: "creatinine", 51006: "bun",
    50931: "glucose", 50983: "sodium", 50902: "chloride", 50882: "bicarbonate",
    50868: "anion_gap", 50893: "calcium", 50970: "phosphate", 50862: "albumin",
    50885: "bilirubin_total", 50861: "alt", 50878: "ast", 50813: "lactate",
    51222: "hemoglobin", 51221: "hematocrit", 51265: "platelets", 51301: "wbc",
    51237: "inr", 51274: "pt", 51275: "ptt",
    # новые в v3: сердце, поджелудочная, воспаление, газы крови, формула крови
    51003: "troponin_t", 50963: "ntprobnp", 50956: "lipase", 50910: "ck", 50889: "crp",
    50863: "alk_phos", 50820: "ph", 50818: "pco2", 51277: "rdw", 51256: "neutrophils",
    51244: "lymphocytes",
}
# ключевое слово, которое должно встречаться в названии из d_labitems (для проверки itemid)
LAB_CHECK = {
    "potassium": "potassium", "magnesium": "magnesium", "creatinine": "creatinine",
    "bun": "urea", "glucose": "glucose", "sodium": "sodium", "chloride": "chloride",
    "bicarbonate": "bicarbonate", "anion_gap": "anion", "calcium": "calcium",
    "phosphate": "phosph", "albumin": "albumin", "bilirubin_total": "bilirubin", "alt": "alanine",
    "ast": "asparate", "lactate": "lactate", "hemoglobin": "hemoglobin", "hematocrit": "hematocrit",
    "platelets": "platelet", "wbc": "white", "inr": "inr", "pt": "pt", "ptt": "ptt",
    "troponin_t": "troponin", "ntprobnp": "ntprobnp", "lipase": "lipase", "ck": "creatine kinase",
    "crp": "c-reactive", "alk_phos": "alkaline", "ph": "ph", "pco2": "pco2", "rdw": "rdw",
    "neutrophils": "neutrophils", "lymphocytes": "lymphocytes",
}


def apply_task(task):
    """Переключает глобальные настройки под постановку задачи (вызывается из main по --task)."""
    global TASK, OUT_PATH, LABEL_HI_HOURS, DOSE_MODE, LAB_WINDOW_HOURS, EVENT_WINDOW_HOURS
    cfg = TASK_CONFIG[task]
    TASK, OUT_PATH = task, cfg["out"]
    LABEL_HI_HOURS, DOSE_MODE = cfg["label_hi"], cfg["dose_mode"]
    LAB_WINDOW_HOURS, EVENT_WINDOW_HOURS = cfg["lab_window"], cfg["event_window"]


def path_of(name):
    if name.startswith("ed/"):
        return f"{ed_dir()}/{name[3:]}.csv.gz"
    return f"{MIMIC_DIR}/{name}.csv.gz"


def ed_dir():
    if ED_DIR:
        return ED_DIR
    import glob
    base = os.path.dirname(os.path.dirname(MIMIC_DIR.rstrip("/")))      # .../files/mimiciv/3.1/hosp -> .../files
    base = os.path.dirname(base)
    cands = sorted(glob.glob(os.path.join(base, "mimic-iv-ed", "*", "ed")))
    return cands[-1] if cands else os.path.join(base, "mimic-iv-ed", "2.2", "ed")


def have(name):
    ok = os.path.exists(path_of(name))
    if not ok:
        print(f"  [skip] нет файла {path_of(name)}")
    return ok


_ENTERAL = r"^(?:PO|NG|OG|ORAL|SL|BUCCAL|G TUBE|J TUBE|PEG|NG/OG|PO/NG|PO/OG|DHT)\b"


def route_group(r):
    """Свободный текст пути введения -> группа: ENTERAL / IV / SC / IM / прочее как есть."""
    r = r.fillna("UNKNOWN").astype(str).str.upper().str.strip()
    return pd.Series(np.select([r.str.contains(_ENTERAL, regex=True),
                                r.str.contains(r"\bIV", regex=True),
                                r.str.contains(r"^(?:SC|SUBCUT)", regex=True),
                                r.str.contains(r"^IM\b", regex=True)],
                               ["ENTERAL", "IV", "SC", "IM"], default=r), index=r.index)


_SALT_FIRST = {"potassium", "magnesium", "polyethylene", "glucose", "sodium", "calcium"}


def drug_key(d):
    """Ключ для поиска целевого препарата в свободном тексте ED-таблиц: 'oxycodone (immediate release)'
    -> 'oxycodone', 'metoprolol tartrate' -> 'metoprolol', 'potassium chloride' -> 'potassium chloride'."""
    w = re.sub(r"\(.*?\)", "", d).strip().lower().split()
    if not w:
        return d.lower()
    return " ".join(w[:2]) if w[0] in _SALT_FIRST and len(w) > 1 else w[0]


def to_seconds(s):
    """Строки 'YYYY-MM-DD[ HH:MM:SS]' -> секунды (float, NaN для пропусков). Без pandas-парсера дат."""
    v = s.astype(object).where(s.notna(), "NaT").astype(str).to_numpy()
    try:
        t = v.astype("datetime64[s]")
    except ValueError:      # редкие кривые строки: поштучно
        def one(x):
            try:
                return np.datetime64(x, "s")
            except ValueError:
                return np.datetime64("NaT")
        t = np.array([one(x) for x in v], dtype="datetime64[s]")
    out = t.astype("int64").astype("float64")
    out[np.isnat(t)] = np.nan
    return out


def _vocab(s, by="hadm"):
    """Подмножество для подсчёта частот словаря: только обучающая часть (by = hadm — индекс/значения hadm_id,
    stay — stay_id). Значения s — то, что считаем; ключ берётся из индекса s."""
    keys = VOCAB_HADM if by == "hadm" else VOCAB_STAYS
    return s if keys is None else s[s.index.isin(keys)]


def _collapse_rare(s, top=8, other="OTHER"):
    keep = (_vocab(s) if s.index.name == "hadm_id" else s).value_counts().head(top).index
    return s.where(s.isin(keep), other)


def _admit_windows(adm, hadm_ids, lo_h, hi_h):
    """Окно [admit + lo_h, admit + hi_h] (секунды) на каждую госпитализацию, отсортировано по t_lo."""
    sub = adm[adm["hadm_id"].isin(hadm_ids)][["subject_id", "hadm_id", "admit_s"]].dropna()
    return pd.DataFrame({"subject_id": sub["subject_id"].astype("int64").values,
                         "hadm_id": sub["hadm_id"].astype("int64").values,
                         "t_lo": (sub["admit_s"] + lo_h * 3600).astype("int64").values,
                         "t_hi": (sub["admit_s"] + hi_h * 3600).astype("int64").values}
                        ).sort_values("t_lo")


def _window_join(ev, win):
    """ev: subject_id (int64), t (int64, секунды) + любые колонки -> только события внутри окна
    какой-либо госпитализации пациента, с колонкой hadm_id."""
    ev = ev.sort_values("t")
    m = pd.merge_asof(ev, win, left_on="t", right_on="t_lo", by="subject_id", direction="backward")
    m = m[m["hadm_id"].notna() & (m["t"] <= m["t_hi"])].copy()
    m["hadm_id"] = m["hadm_id"].astype("int64")
    return m.drop(columns=["t_lo", "t_hi"])


def _cache_key(*parts):
    return hashlib.md5(json.dumps(parts, default=str).encode()).hexdigest()[:8]


# ============================================================
# 1. ТАБЛИЦЫ
# ============================================================
def load_small_tables():
    print("[load] patients, admissions, diagnoses_icd...")
    patients = pd.read_csv(path_of("patients"),
                           usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    want = ["subject_id", "hadm_id", "admittime", "dischtime", "admission_type", "insurance",
            "marital_status", "race", "admission_location", "edregtime", "edouttime", "language"]
    have_cols = set(pd.read_csv(path_of("admissions"), nrows=0).columns)
    cols = [c for c in want if c in have_cols]
    admissions = pd.read_csv(path_of("admissions"), usecols=cols,
                             dtype={c: str for c in ["admittime", "dischtime", "edregtime", "edouttime"]
                                    if c in cols})
    admissions["admit_s"] = to_seconds(admissions["admittime"])
    admissions["disch_s"] = to_seconds(admissions["dischtime"])
    diagnoses = pd.read_csv(path_of("diagnoses_icd"), usecols=["hadm_id", "icd_code", "icd_version"],
                            dtype={"icd_code": str, "icd_version": "int8", "hadm_id": "int64"})
    return patients, admissions, diagnoses


PRESC_EXTRA_COLS = ["starttime", "route", "doses_per_24_hrs"]   # v4: время и путь введения


def _cache_path(n_drugs, min_freq, n_candidates):
    h = hashlib.md5((EXCLUDE_REGEX + json.dumps(DRUG_ALIASES, sort_keys=True)).encode()).hexdigest()[:8]
    return os.path.join(CACHE_DIR, f"presc_v4_top{n_drugs}_f{min_freq}_c{n_candidates}_{h}.pkl")


def load_prescriptions_topk(n_drugs, min_freq, n_candidates=N_CANDIDATES, chunksize=CHUNKSIZE):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = _cache_path(n_drugs, min_freq, n_candidates)
    if os.path.exists(cache_path):
        print(f"[cache] загружаю {cache_path}")
        return pd.read_pickle(cache_path)

    path = path_of("prescriptions")
    print("[pass 1] подсчёт частот препаратов...")
    counts = pd.Series(dtype="float64")
    for i, ch in enumerate(pd.read_csv(path, usecols=["drug"], dtype=str, chunksize=chunksize)):
        counts = counts.add(ch["drug"].dropna().str.strip().str.lower().replace(DRUG_ALIASES).value_counts(),
                            fill_value=0)
        print(f"  chunk {i + 1}", end="\r")
    print()
    excluded = pd.Series(counts.index, index=counts.index).str.contains(EXCLUDE_PATTERN)
    counts = counts[~excluded.values].groupby(level=0).sum()
    candidates = set(counts.sort_values(ascending=False).head(n_candidates).index)

    print("[pass 2] выбор строк кандидатов...")
    header = set(pd.read_csv(path, nrows=0).columns)
    cols = ["hadm_id", "drug", "dose_val_rx", "dose_unit_rx"] + [c for c in PRESC_EXTRA_COLS if c in header]
    parts, all_hadm = [], set()
    for i, ch in enumerate(pd.read_csv(path, usecols=cols, chunksize=chunksize,
                                       dtype={"drug": str, "dose_val_rx": str, "dose_unit_rx": str,
                                              "starttime": str, "route": str, "doses_per_24_hrs": str})):
        ch = ch.dropna(subset=["hadm_id"]).copy()
        ch["hadm_id"] = ch["hadm_id"].astype("int64")
        all_hadm.update(ch["hadm_id"].unique().tolist())
        ch["drug_norm"] = ch["drug"].str.strip().str.lower().replace(DRUG_ALIASES)
        parts.append(ch[ch["drug_norm"].isin(candidates)].drop(columns="drug"))
        print(f"  chunk {i + 1}", end="\r")
    print()
    presc = pd.concat(parts, ignore_index=True)
    freq = presc.groupby("drug_norm")["hadm_id"].nunique().sort_values(ascending=False)
    top_drugs = freq[freq >= min_freq].head(n_drugs).index.tolist()
    presc = presc[presc["drug_norm"].isin(top_drugs)].reset_index(drop=True)
    out = (top_drugs, presc, sorted(all_hadm))
    pd.to_pickle(out, cache_path)
    print(f"[cache] сохранено в {cache_path}")
    return out


# ============================================================
# 2. МЕТКИ
# ============================================================
_RANGE = re.compile(r"^\s*([\d.]+)\s*-\s*([\d.]+)\s*$")


def parse_dose(s):
    """'5' -> 5; '5-10' -> 7.5; прочее -> NaN."""
    num = pd.to_numeric(s, errors="coerce").astype("float64")
    miss = num.isna() & s.notna()
    if miss.any():
        ext = s[miss].str.extract(_RANGE)
        lo = pd.to_numeric(ext[0], errors="coerce").astype("float64")
        hi = pd.to_numeric(ext[1], errors="coerce").astype("float64")
        num.loc[miss] = ((lo + hi) / 2.0).values
    return num


def _presence_and_dose(presc, top_drugs, hadm_ids, dose_mode):
    presence = (presc.groupby(["hadm_id", "drug_norm"]).size().unstack(fill_value=0)
                .reindex(index=hadm_ids, columns=top_drugs, fill_value=0))
    y = (presence > 0).astype(np.float32)
    valid = presc[presc["dose_ok"]]
    if dose_mode in ("first", "last"):
        first = valid.sort_values("t_start").drop_duplicates(["hadm_id", "drug_norm"], keep=dose_mode)
        dose = first.set_index(["hadm_id", "drug_norm"])["dose"].unstack()
    else:
        dose = valid.groupby(["hadm_id", "drug_norm"])["dose"].median().unstack()
    return y, dose.reindex(index=hadm_ids, columns=top_drugs)


def build_labels(presc, top_drugs, hadm_ids, admissions):
    """Возвращает (y_class, dose) для МЕТКИ (по постановке TASK), (y_full, dose_full) за всю госпитализацию
    (для признаков prior_rx), доминирующую пару «единица|путь» и её долю по каждому препарату."""
    presc = presc.copy()
    presc["dose"] = parse_dose(presc["dose_val_rx"])
    presc["route_g"] = route_group(presc["route"]) if "route" in presc else "UNKNOWN"
    presc["unit_route"] = presc["dose_unit_rx"].fillna("?").astype(str) + "|" + presc["route_g"].astype(str)
    admit_s = admissions.drop_duplicates("hadm_id").set_index("hadm_id")["admit_s"]
    if "starttime" in presc:
        presc["t_start"] = to_seconds(presc["starttime"])
    else:
        presc["t_start"] = presc["hadm_id"].map(admit_s)
    presc["h_from_admit"] = (presc["t_start"] - presc["hadm_id"].map(admit_s)) / 3600.0

    pos = presc[presc["dose"].notna() & (presc["dose"] > 0)]
    dominant = pos.groupby("drug_norm")["unit_route"].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else None)
    presc["dose_ok"] = (presc["dose"].notna() & (presc["dose"] > 0)
                        & (presc["unit_route"] == presc["drug_norm"].map(dominant)))
    share = (pos["unit_route"] == pos["drug_norm"].map(dominant)).groupby(pos["drug_norm"]).mean()

    y_full, dose_full = _presence_and_dose(presc, top_drugs, hadm_ids, "median")
    if PRIOR_DOSE_EXTRA:
        # для признаков истории: первая и последняя доза за всю (прошлую) госпитализацию
        HIST_DOSES["firstdose"] = _presence_and_dose(presc, top_drugs, hadm_ids, "first")[1]
        HIST_DOSES["lastdose"] = _presence_and_dose(presc, top_drugs, hadm_ids, "last")[1]
    if LABEL_HI_HOURS is None:
        y_lab, dose_lab = _presence_and_dose(presc, top_drugs, hadm_ids, DOSE_MODE)
    else:
        early = presc[presc["h_from_admit"] <= LABEL_HI_HOURS]     # NaN время -> не попадает в окно
        if PRE_ADMIT:
            # назначенное до формального поступления (ожидание в ED) уже известно в момент прогноза:
            # это признак, а метка — только новые назначения в [0, label_hi] ч
            pre = presc[presc["h_from_admit"] < 0]
            PRE_ADMIT_DF["pre"] = _presence_and_dose(pre, top_drugs, hadm_ids, "median")[0]
            early = early[early["h_from_admit"] >= 0]
            print(f"[labels] --pre-admit: пар (госпитализация, препарат) с назначением до admittime: "
                  f"{int(PRE_ADMIT_DF['pre'].values.sum())}")
        y_lab, dose_lab = _presence_and_dose(early, top_drugs, hadm_ids, DOSE_MODE)
        print(f"[labels] окно метки: до admit + {LABEL_HI_HOURS} ч | препаратов на госпитализацию "
              f"{y_lab.values.sum(1).mean():.2f} (за всю госпитализацию {y_full.values.sum(1).mean():.2f})")
    print("[labels] доминирующая пара «единица|путь» и доля назначений с ней:")
    for d in top_drugs:
        print(f"  {d:36s} {str(dominant.get(d)):18s} {share.get(d, float('nan')):.2f}")
    return y_lab, dose_lab, y_full, dose_full, dominant, share


# ============================================================
# 3. ПРИЗНАКИ ПО ГРУППАМ (каждая функция -> DataFrame с индексом hadm_ids)
# ============================================================
def f_demographics(adm, patients, hadm_ids):
    a = adm.merge(patients, on="subject_id", how="left").set_index("hadm_id").reindex(hadm_ids)
    admit_year = a["admittime"].astype(str).str[:4].astype(int)
    out = pd.DataFrame(index=hadm_ids)
    out["age_at_admit"] = (a["anchor_age"] + (admit_year - a["anchor_year"])).astype(np.float32)
    a["race"] = _collapse_rare(a["race"].fillna("UNKNOWN"))
    cat_cols = ["gender", "insurance", "marital_status", "race"]
    if "language" in a.columns:
        a["language"] = np.where(a["language"].fillna("").str.upper().str.startswith("ENG"), "ENGLISH",
                                 np.where(a["language"].isna(), "UNKNOWN", "OTHER"))
        cat_cols.append("language")
    return pd.concat([out, pd.get_dummies(a[cat_cols], dummy_na=True, dtype=np.float32)], axis=1)


def f_admission(adm, hadm_ids):
    a = adm.set_index("hadm_id").reindex(hadm_ids)
    parts = [pd.get_dummies(a[["admission_type"]], dummy_na=True, dtype=np.float32)]
    if "admission_location" in a.columns:
        loc = _collapse_rare(a["admission_location"].fillna("UNKNOWN"), top=10)
        parts.append(pd.get_dummies(loc, prefix="admit_loc", dtype=np.float32))
    out = pd.DataFrame(index=hadm_ids)
    out["admit_hour"] = pd.to_numeric(a["admittime"].astype(str).str[11:13], errors="coerce")
    if "edregtime" in a.columns:
        ed_h = (to_seconds(a["edouttime"]) - to_seconds(a["edregtime"])) / 3600.0
        out["came_via_ed"] = (~np.isnan(ed_h)).astype(np.float32)
        out["ed_hours"] = np.clip(ed_h, 0, 72)            # NaN -> флаг __missing + медиана
    # история госпитализаций (по ВСЕМ госпитализациям пациента, не только с назначениями)
    allad = adm.sort_values(["subject_id", "admit_s", "hadm_id"])
    prev_disch = allad.groupby("subject_id")["disch_s"].shift(1)
    hist = pd.DataFrame({
        "n_prior_admissions": allad.groupby("subject_id").cumcount().astype(np.float32).values,
        "days_since_prev_discharge": ((allad["admit_s"] - prev_disch) / 86400.0).clip(lower=0).values,
    }, index=allad["hadm_id"].values)
    out = out.join(hist.reindex(hadm_ids))
    return pd.concat(parts + [out], axis=1)


def _prior_matrix(adm, B):
    """B: hadm x признаки (0/1) по ВСЕМ госпитализациям -> «было ли в прошлых госпитализациях»."""
    allad = adm.sort_values(["subject_id", "admit_s", "hadm_id"])
    B = B.reindex(index=allad["hadm_id"].values, fill_value=0)
    subj = allad["subject_id"].values
    return B.groupby(subj).cummax().groupby(subj).shift(1).fillna(0.0)


def f_prior_dx(adm, diagnoses, hadm_ids, n_icd):
    dx = diagnoses.copy()
    dx["code"] = dx["icd_version"].astype(str) + "_" + dx["icd_code"].str[:3]
    top_codes = _vocab(dx.set_index("hadm_id")["code"]).value_counts().head(n_icd).index
    dx = dx[dx["code"].isin(top_codes)]
    B = pd.crosstab(dx["hadm_id"], dx["code"]).clip(upper=1).reindex(columns=top_codes, fill_value=0)
    prior = _prior_matrix(adm, B.astype(np.float32))
    prior.columns = [f"prior_dx_{c}" for c in prior.columns]
    return prior.reindex(hadm_ids).fillna(0.0)


def f_current_dx(diagnoses, hadm_ids, n_icd):
    dx = diagnoses.copy()
    dx["code"] = dx["icd_version"].astype(str) + "_" + dx["icd_code"].str[:3]
    top_codes = _vocab(dx.set_index("hadm_id")["code"]).value_counts().head(n_icd).index
    dx = dx[dx["code"].isin(top_codes)]
    B = pd.crosstab(dx["hadm_id"], dx["code"]).clip(upper=1).reindex(index=hadm_ids, columns=top_codes,
                                                                       fill_value=0)
    B.columns = [f"cur_dx_{c}" for c in B.columns]
    return B.astype(np.float32)


def f_prior_rx(adm, y_class_df, dose_df, top_drugs, hadm_ids, extra=None):
    """Получал ли препарат k в прошлых госпитализациях и последняя прошлая доза (log1p, исходные единицы):
    медиана за последнюю прошлую госпитализацию с этим препаратом. extra = {имя: таблица доз} — то же для
    других сводок дозы (--prior-dose-extra: первая и последняя доза той госпитализации -> prior_firstdose_X,
    prior_lastdose_X)."""
    sub = adm[adm["hadm_id"].isin(hadm_ids)].sort_values(["subject_id", "admit_s", "hadm_id"])
    order, subj = sub["hadm_id"].values, sub["subject_id"].values
    P = y_class_df.reindex(order)
    prior_any = P.groupby(subj).cummax().groupby(subj).shift(1).fillna(0.0)
    D = dose_df.reindex(order)
    last_dose = D.groupby(subj).ffill().groupby(subj).shift(1)
    last_dose = np.log1p(last_dose.clip(lower=0)).fillna(0.0)
    prior_any.columns = [f"prior_rx_{c}" for c in top_drugs]
    last_dose.columns = [f"prior_dose_{c}" for c in top_drugs]
    parts = [prior_any, last_dose]
    for name, df in (extra or {}).items():
        E = df.reindex(order)
        E = np.log1p(E.groupby(subj).ffill().groupby(subj).shift(1).clip(lower=0)).fillna(0.0)
        E.columns = [f"prior_{name}_{c}" for c in top_drugs]
        parts.append(E)
    return pd.concat(parts, axis=1).reindex(hadm_ids).astype(np.float32)


def _history_order(adm, hadm_ids):
    """Госпитализации когорты по пациенту и времени; для каждой — строки предыдущих (только закончившихся
    до её начала), самая свежая первой: (idx (N, HIST_LEN) с -1, давность в днях (N, HIST_LEN))."""
    sub = (adm[adm["hadm_id"].isin(hadm_ids)].drop_duplicates("hadm_id")
           .set_index("hadm_id").reindex(hadm_ids).reset_index())
    sub["row"] = np.arange(len(sub))
    sub = sub.sort_values(["subject_id", "admit_s", "hadm_id"])
    idx = np.full((len(sub), HIST_LEN), -1, np.int32)
    gap = np.zeros((len(sub), HIST_LEN), np.float32)
    rows, subj = sub["row"].values, sub["subject_id"].values
    adm_s, dis_s = sub["admit_s"].values, sub["disch_s"].values
    start = np.r_[0, np.flatnonzero(subj[1:] != subj[:-1]) + 1, len(sub)]
    for a, b in zip(start[:-1], start[1:]):
        for j in range(a + 1, b):
            prev = [i for i in range(j - 1, a - 1, -1) if dis_s[i] <= adm_s[j]][:HIST_LEN]
            if prev:
                idx[rows[j], :len(prev)] = rows[prev]
                gap[rows[j], :len(prev)] = (adm_s[j] - dis_s[prev]) / 86400.0
    return idx, gap


def history_arrays(adm, diagnoses, y_full_df, dose_full_df, hadm_ids):
    """--export-history: таблица госпитализаций (препараты, log1p медианной дозы, диагнозы top-200, длительность)
    и для каждой госпитализации — строки до HIST_LEN предыдущих."""
    dx = diagnoses.copy()
    dx["code"] = dx["icd_version"].astype(str) + "_" + dx["icd_code"].str[:3]
    top_codes = _vocab(dx.set_index("hadm_id")["code"]).value_counts().head(HIST_N_DX).index
    dx = dx[dx["code"].isin(top_codes)]
    B = pd.crosstab(dx["hadm_id"], dx["code"]).clip(upper=1).reindex(index=hadm_ids, columns=top_codes, fill_value=0)
    a = adm.drop_duplicates("hadm_id").set_index("hadm_id").reindex(hadm_ids)
    los = np.log1p(((a["disch_s"] - a["admit_s"]) / 86400.0).clip(lower=0).fillna(0).values).astype(np.float32)
    idx, gap = _history_order(adm, hadm_ids)
    print(f"[history] госпитализаций с историей: {(idx[:, 0] >= 0).mean():.3f}; "
          f"среднее число прошлых (до {HIST_LEN}): {(idx >= 0).sum(1).mean():.2f}")
    return dict(hist_rx=y_full_df.reindex(hadm_ids).values.astype(np.uint8),
                hist_dose=np.log1p(dose_full_df.reindex(hadm_ids).clip(lower=0).fillna(0).values).astype(np.float16),
                hist_dx=B.values.astype(np.uint8), hist_los=los, hist_idx=idx, hist_gap=gap,
                hist_dx_codes=list(top_codes))


def f_hist_agg(adm, y_full_df, dose_full_df, top_drugs, hadm_ids):
    """--hist-agg: то же, что видит последовательная модель, в виде сводок для деревьев: по препарату — в скольких
    прошлых госпитализациях (из HIST_LEN) был, давность последней такой (дни, log1p; нет = 10 лет),
    средняя log1p-доза по ним."""
    idx, gap = _history_order(adm, hadm_ids)
    R = y_full_df.reindex(hadm_ids).values.astype(np.float32)
    D = np.log1p(dose_full_df.reindex(hadm_ids).clip(lower=0).fillna(0).values).astype(np.float32)
    n = np.zeros(R.shape, np.float32)
    rec = np.full(R.shape, np.log1p(3650.0), np.float32)
    sdose = np.zeros(R.shape, np.float32)
    for l in range(HIST_LEN - 1, -1, -1):                   # от старых к свежим: давность перезаписывается свежей
        has = idx[:, l] >= 0
        r, dd = R[idx[has, l]], D[idx[has, l]]
        n[has] += r
        sdose[has] += dd
        g = np.log1p(np.clip(gap[has, l], 0, None))[:, None]
        rec[has] = np.where(r > 0, g, rec[has])
    mean_dose = np.divide(sdose, n, out=np.zeros_like(sdose), where=n > 0)
    cols = ([f"hist_n_{c}" for c in top_drugs] + [f"hist_recency_{c}" for c in top_drugs]
            + [f"hist_meandose_{c}" for c in top_drugs])
    return pd.DataFrame(np.hstack([np.log1p(n), rec, mean_dose]), index=hadm_ids, columns=cols)


def f_services(hadm_ids):
    if not have("services"):
        return None
    sv = pd.read_csv(path_of("services"), usecols=["hadm_id", "transfertime", "curr_service"],
                     dtype={"transfertime": str, "curr_service": str})
    first = sv.sort_values(["hadm_id", "transfertime"]).drop_duplicates("hadm_id").set_index("hadm_id")
    first = first.reindex(hadm_ids)
    return pd.get_dummies(first["curr_service"].fillna("UNKNOWN"), prefix="service", dtype=np.float32)


def f_omr(adm, hadm_ids):
    if not have("omr"):
        return None
    print("[omr] вес / ИМТ / рост / давление / eGFR до поступления...")
    om = pd.read_csv(path_of("omr"), usecols=["subject_id", "chartdate", "result_name", "result_value"],
                     dtype={"chartdate": str, "result_name": str, "result_value": str})
    name = om["result_name"].str.lower().fillna("")
    om["day"] = np.floor(to_seconds(om["chartdate"]) / 86400.0)
    sub = adm[adm["hadm_id"].isin(hadm_ids)][["subject_id", "hadm_id", "admit_s"]].copy()
    sub["admit_day"] = np.floor(sub["admit_s"] / 86400.0)
    sub = sub.dropna(subset=["admit_day"])
    sub["admit_day"] = sub["admit_day"].astype("int64")
    sub = sub.sort_values("admit_day")

    bp = om["result_value"].str.extract(r"^\s*(\d+)\s*/\s*(\d+)")
    num = pd.to_numeric(om["result_value"], errors="coerce")
    # eGFR в omr часто записан как ">60" — берём первое число из строки (в v2 из-за этого было 0%)
    num_any = pd.to_numeric(om["result_value"].str.extract(r"([\d.]+)")[0], errors="coerce")
    measures = {
        "omr_weight_kg": (name.str.startswith("weight"), num * 0.45359237, (20, 300)),
        "omr_bmi": (name.str.startswith("bmi"), num, (10, 80)),
        "omr_height_cm": (name.str.startswith("height"), num * 2.54, (120, 220)),
        "omr_sbp": (name.str.startswith("blood pressure"), pd.to_numeric(bp[0], errors="coerce"), (60, 260)),
        "omr_dbp": (name.str.startswith("blood pressure"), pd.to_numeric(bp[1], errors="coerce"), (30, 160)),
        "omr_egfr": (name.str.contains("egfr"), num_any, (1, 200)),
    }
    out = pd.DataFrame(index=hadm_ids)
    for col, (mask, val, (lo, hi)) in measures.items():
        r = pd.DataFrame({"subject_id": om["subject_id"], "day": om["day"], "val": val})[mask]
        r = r.dropna()
        r = r[(r["val"] >= lo) & (r["val"] <= hi)]
        if r.empty:
            print(f"  {col}: нет значений")
            continue
        r["day"] = r["day"].astype("int64")
        r = r.sort_values("day")
        m = pd.merge_asof(sub, r, left_on="admit_day", right_on="day", by="subject_id",
                          direction="backward", allow_exact_matches=True)
        m.loc[(m["admit_day"] - m["day"]) > OMR_MAX_DAYS, "val"] = np.nan
        out[col] = m.set_index("hadm_id")["val"].reindex(hadm_ids).astype(np.float32)
        print(f"  {col}: есть у {out[col].notna().mean():.1%} госпитализаций")
    return out


def f_labs(adm, hadm_ids):
    if not have("labevents"):
        return None
    lo_h, hi_h = LAB_WINDOW_HOURS
    key = hashlib.md5(json.dumps([sorted(LAB_ITEMS), lo_h, hi_h, len(hadm_ids),
                                  int(hadm_ids[0]), int(hadm_ids[-1])]).encode()).hexdigest()[:8]
    cache = os.path.join(CACHE_DIR, f"labs_first_{key}.pkl")
    if os.path.exists(cache):
        print(f"[cache] анализы: {cache}")
        long = pd.read_pickle(cache)
    else:
        if os.path.exists(path_of("d_labitems")):
            dl = pd.read_csv(path_of("d_labitems")).set_index("itemid")
            for it, nm in LAB_ITEMS.items():
                if it not in dl.index:
                    print(f"  ВНИМАНИЕ: itemid {it} ({nm}) нет в d_labitems")
                    continue
                label = f"{dl.loc[it, 'label']} [{dl.loc[it, 'fluid']}]"
                ok = LAB_CHECK[nm] in str(dl.loc[it, "label"]).lower()
                print(f"  {it:6d} {nm:16s} -> {label}{'' if ok else '   <-- ПРОВЕРЬТЕ'}")

        win = _admit_windows(adm, hadm_ids, lo_h, hi_h)
        subj_set = set(win["subject_id"].tolist())
        items = set(LAB_ITEMS)

        print(f"[labevents] первые значения {len(items)} анализов в окне {LAB_WINDOW_HOURS} ч "
              f"(файл большой, это займёт время)...")
        t_start = time.time()
        parts = []
        reader = pd.read_csv(path_of("labevents"), usecols=["subject_id", "itemid", "charttime", "valuenum"],
                             dtype={"subject_id": "int64", "itemid": "int32", "charttime": str,
                                    "valuenum": "float64"}, chunksize=LAB_CHUNKSIZE)
        for i, ch in enumerate(reader):
            ch = ch[ch["itemid"].isin(items) & ch["valuenum"].notna()]
            ch = ch[ch["subject_id"].isin(subj_set)]
            if not ch.empty:
                t = to_seconds(ch["charttime"])
                ch = ch.assign(t=t).dropna(subset=["t"]).drop(columns="charttime")
                ch["t"] = ch["t"].astype("int64")
                m = _window_join(ch, win)
                m = m.sort_values("t").drop_duplicates(["hadm_id", "itemid"], keep="first")
                parts.append(m[["hadm_id", "itemid", "t", "valuenum"]])
            print(f"  chunk {i + 1} | {(time.time() - t_start) / 60:.1f} мин", end="\r")
        print()
        long = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["hadm_id", "itemid", "t", "valuenum"])
        long = long.sort_values("t").drop_duplicates(["hadm_id", "itemid"], keep="first")
        long["hadm_id"] = long["hadm_id"].astype("int64")
        pd.to_pickle(long, cache)
        print(f"[cache] анализы сохранены в {cache}")

    wide = long.pivot(index="hadm_id", columns="itemid", values="valuenum")
    wide = wide.reindex(index=hadm_ids, columns=sorted(LAB_ITEMS))
    wide.columns = [f"lab_{LAB_ITEMS[c]}" for c in wide.columns]
    for c in wide.columns:
        print(f"  {c:22s} есть у {wide[c].notna().mean():.1%} госпитализаций")
    return wide.astype(np.float32)


def f_transfers(adm, hadm_ids):
    """Первое отделение госпитализации, ICU в окне, число переводов в окне, ICU в прошлых госпитализациях."""
    if not have("transfers"):
        return None
    print("[transfers] отделения и переводы...")
    tr = pd.read_csv(path_of("transfers"), usecols=["subject_id", "hadm_id", "eventtype", "careunit", "intime"],
                     dtype={"eventtype": str, "careunit": str, "intime": str})
    tr = tr.dropna(subset=["hadm_id"]).copy()
    tr["hadm_id"] = tr["hadm_id"].astype("int64")
    tr["t"] = to_seconds(tr["intime"])
    tr["eventtype"] = tr["eventtype"].fillna("").str.lower()
    tr["is_icu"] = tr["careunit"].fillna("").str.contains(ICU_REGEX, case=False, regex=True)
    admit_s = adm.drop_duplicates("hadm_id").set_index("hadm_id")["admit_s"]
    tr["dt_h"] = (tr["t"] - tr["hadm_id"].map(admit_s)) / 3600.0

    first = (tr[tr["eventtype"] == "admit"].sort_values(["hadm_id", "t"])
             .drop_duplicates("hadm_id").set_index("hadm_id")["careunit"])
    first = _collapse_rare(first.reindex(hadm_ids).fillna("UNKNOWN"), top=N_CAREUNITS)
    out = pd.get_dummies(first, prefix="first_unit", dtype=np.float32)
    out.index = hadm_ids

    lo, hi = EVENT_WINDOW_HOURS
    early = tr[(tr["dt_h"] >= lo) & (tr["dt_h"] <= hi) & (tr["eventtype"] != "discharge")]
    out["icu_in_window"] = (early[early["is_icu"]].groupby("hadm_id").size()
                            .reindex(hadm_ids).fillna(0).gt(0).astype(np.float32).values)
    out["n_transfers_window"] = early.groupby("hadm_id").size().reindex(hadm_ids).fillna(0).astype(np.float32).values

    icu_hadm = pd.Index(tr.loc[tr["is_icu"], "hadm_id"].unique())
    B = pd.DataFrame({"prior_icu": np.ones(len(icu_hadm), dtype=np.float32)}, index=icu_hadm)
    out["prior_icu"] = _prior_matrix(adm, B)["prior_icu"].reindex(hadm_ids).fillna(0.0).astype(np.float32).values
    print(f"  первое отделение: {first.nunique()} категорий | ICU в окне у {out['icu_in_window'].mean():.1%} | "
          f"ICU в прошлом у {out['prior_icu'].mean():.1%}")
    return out


def f_micro(adm, hadm_ids):
    """Какие образцы на посев ВЗЯТЫ в окне (без результатов): тип образца (top-N) и их число."""
    if not have("microbiologyevents"):
        return None
    print("[micro] посевы, взятые в окне...")
    mb = pd.read_csv(path_of("microbiologyevents"),
                     usecols=["subject_id", "micro_specimen_id", "chartdate", "charttime", "spec_type_desc"],
                     dtype={"chartdate": str, "charttime": str, "spec_type_desc": str})
    mb = mb.drop_duplicates("micro_specimen_id")     # в таблице строка на организм/антибиотик, нам нужен образец
    t = to_seconds(mb["charttime"])
    t_day = to_seconds(mb["chartdate"])
    mb["t"] = np.where(np.isnan(t), t_day + 12 * 3600, t)   # без времени -> полдень даты взятия
    mb = mb.dropna(subset=["t"]).copy()
    mb["t"] = mb["t"].astype("int64")
    mb["subject_id"] = mb["subject_id"].astype("int64")

    win = _admit_windows(adm, hadm_ids, *EVENT_WINDOW_HOURS)
    m = _window_join(mb[["subject_id", "t", "spec_type_desc"]], win)
    out = pd.DataFrame(index=hadm_ids)
    if m.empty:
        print("  нет посевов в окне")
        return None
    spec = _collapse_rare(m["spec_type_desc"].fillna("UNKNOWN").str.upper(), top=N_MICRO_SPEC)
    B = pd.crosstab(m["hadm_id"], spec).clip(upper=1)
    B.columns = [f"micro_{c}" for c in B.columns]
    out = B.reindex(hadm_ids).fillna(0.0).astype(np.float32)
    out["micro_n_specimens"] = np.log1p(m.groupby("hadm_id").size().reindex(hadm_ids).fillna(0)).astype(np.float32)
    print(f"  посевы в окне у {(out['micro_n_specimens'] > 0).mean():.1%} госпитализаций | "
          f"типы: {list(B.columns)}")
    return out


def f_poe(adm, hadm_ids):
    """Немедикаментозные заказы врача в окне: log1p числа по типу заказа + наличие top-N подтипов."""
    if not have("poe"):
        return None
    lo_h, hi_h = EVENT_WINDOW_HOURS
    key = _cache_key("poe", lo_h, hi_h, sorted(POE_EXCLUDE_TYPES), len(hadm_ids),
                     int(hadm_ids[0]), int(hadm_ids[-1]))
    cache = os.path.join(CACHE_DIR, f"poe_window_{key}.pkl")
    if os.path.exists(cache):
        print(f"[cache] заказы poe: {cache}")
        long = pd.read_pickle(cache)
    else:
        win = _admit_windows(adm, hadm_ids, lo_h, hi_h)
        subj_set = set(win["subject_id"].tolist())
        print(f"[poe] заказы в окне {EVENT_WINDOW_HOURS} ч без {POE_EXCLUDE_TYPES} (файл большой)...")
        t_start = time.time()
        parts = []
        reader = pd.read_csv(path_of("poe"),
                             usecols=["subject_id", "ordertime", "order_type", "order_subtype", "transaction_type"],
                             dtype={"subject_id": "int64", "ordertime": str, "order_type": str,
                                    "order_subtype": str, "transaction_type": str},
                             chunksize=POE_CHUNKSIZE)
        for i, ch in enumerate(reader):
            ch = ch[(ch["transaction_type"] == "New") & ~ch["order_type"].isin(POE_EXCLUDE_TYPES)]
            ch = ch[ch["subject_id"].isin(subj_set)]
            if not ch.empty:
                t = to_seconds(ch["ordertime"])
                ch = ch.assign(t=t).dropna(subset=["t"])
                ch["t"] = ch["t"].astype("int64")
                m = _window_join(ch[["subject_id", "t", "order_type", "order_subtype"]], win)
                parts.append(m[["hadm_id", "order_type", "order_subtype"]])
            print(f"  chunk {i + 1} | {(time.time() - t_start) / 60:.1f} мин", end="\r")
        print()
        long = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["hadm_id", "order_type", "order_subtype"])
        pd.to_pickle(long, cache)
        print(f"[cache] заказы сохранены в {cache}")
    if long.empty:
        print("  нет заказов в окне")
        return None

    types = pd.crosstab(long["hadm_id"], long["order_type"])
    out = np.log1p(types.reindex(hadm_ids).fillna(0)).astype(np.float32)
    out.columns = [f"poe_n_{c}" for c in out.columns]
    sub = long.dropna(subset=["order_subtype"])
    top_sub = _vocab(sub.set_index("hadm_id")["order_subtype"]).value_counts().head(N_POE_SUBTYPES).index
    sub = sub[sub["order_subtype"].isin(top_sub)]
    S = pd.crosstab(sub["hadm_id"], sub["order_subtype"]).clip(upper=1).reindex(hadm_ids).fillna(0.0)
    S.columns = [f"poe_sub_{c}" for c in S.columns]
    out = pd.concat([out, S.astype(np.float32)], axis=1)
    out["poe_n_total"] = np.log1p(long.groupby("hadm_id").size().reindex(hadm_ids).fillna(0)).astype(np.float32)
    print(f"  заказы в окне у {(out['poe_n_total'] > 0).mean():.1%} госпитализаций | "
          f"типов {types.shape[1]}, подтипов {S.shape[1]}")
    return out


# ============================================================
# 3b. ПРИЁМНОЕ ОТДЕЛЕНИЕ (MIMIC-IV-ED). Связь через edstays.hadm_id; если ED-визитов у госпитализации
#     несколько, берётся последний. События ED учитываются только до среза admit + EVENT_WINDOW_HOURS[1].
# ============================================================
_ED_CACHE = {}
ED_VITALS = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"]


def _ed_stays(adm, hadm_ids):
    if "stays" in _ED_CACHE:
        return _ED_CACHE["stays"]
    if not have("ed/edstays"):
        _ED_CACHE["stays"] = None
        return None
    es = pd.read_csv(path_of("ed/edstays"), usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime",
                                                      "arrival_transport"],
                     dtype={"intime": str, "outtime": str, "arrival_transport": str})
    es = es.dropna(subset=["hadm_id"]).copy()
    es["hadm_id"] = es["hadm_id"].astype("int64")
    es = es[es["hadm_id"].isin(hadm_ids)]
    es["in_s"] = to_seconds(es["intime"])
    es = es.sort_values("in_s").drop_duplicates("hadm_id", keep="last")
    admit_s = adm.drop_duplicates("hadm_id").set_index("hadm_id")["admit_s"]
    es["cut_s"] = es["hadm_id"].map(admit_s) + EVENT_WINDOW_HOURS[1] * 3600
    print(f"[ed] ED-визит есть у {len(es) / len(hadm_ids):.1%} госпитализаций ({ed_dir()})")
    _ED_CACHE["stays"] = es
    return es


def _by_hadm(df, es, hadm_ids):
    """DataFrame с индексом stay_id -> индекс hadm_id (reindex на все hadm_ids, пропуски = NaN)."""
    m = es.set_index("stay_id")["hadm_id"]
    df = df[df.index.isin(m.index)].copy()
    df.index = m.loc[df.index].values
    return df.reindex(hadm_ids)


def _ed_events(name, usecols, es, dtype=None, time_col="charttime"):
    """Строки ED-таблицы по выбранным визитам; если есть время — только до среза."""
    if not have(f"ed/{name}"):
        return None
    df = pd.read_csv(path_of(f"ed/{name}"), usecols=usecols, dtype=dtype)
    df = df[df["stay_id"].isin(set(es["stay_id"]))].copy()
    if time_col in df:
        df["t"] = to_seconds(df[time_col])
        df = df[df["t"] <= df["stay_id"].map(es.set_index("stay_id")["cut_s"])]
    return df


def _target_matches(names, stay_ids, top_drugs, prefix):
    """Есть ли в свободном тексте названия целевого препарата k (по ключу drug_key) -> stay x K."""
    low = names.fillna("").str.lower()
    M = pd.DataFrame({f"{prefix}{d}": low.str.contains(drug_key(d), regex=False).values for d in top_drugs})
    M["stay_id"] = stay_ids.values
    return M.groupby("stay_id").max().astype(np.float32)


def f_ed_triage(adm, hadm_ids):
    es = _ed_stays(adm, hadm_ids)
    if es is None:
        return None
    tg = _ed_events("triage", ["stay_id"] + ED_VITALS + ["acuity", "chiefcomplaint"], es,
                    dtype={"pain": str, "chiefcomplaint": str})
    out = pd.DataFrame(index=hadm_ids)
    if tg is not None:
        tg = tg.drop_duplicates("stay_id").set_index("stay_id")
        num = pd.DataFrame(index=tg.index)
        for c in ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "acuity"]:
            num[f"triage_{c}"] = pd.to_numeric(tg[c], errors="coerce")
        pain = pd.to_numeric(tg["pain"].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
        num["triage_pain"] = pain.where(pain <= 10)
        tok = (tg["chiefcomplaint"].fillna("").str.lower().str.split(r"[,;/]+").explode().str.strip())
        tok = tok[tok.str.len() > 0]
        top = _vocab(tok, "stay").value_counts().head(N_CHIEF_COMPLAINT).index
        tok = tok[tok.isin(top)]
        cc = pd.crosstab(tok.index, tok.values).clip(upper=1).astype(np.float32)
        cc.columns = [f"cc_{c}" for c in cc.columns]
        out = _by_hadm(num, es, hadm_ids).join(_by_hadm(cc, es, hadm_ids).fillna(0.0))
        out[cc.columns] = out[cc.columns].fillna(0.0)
        print(f"  [ed_triage] триаж у {num.shape[0]} визитов | слова жалобы: {list(cc.columns[:8])} ...")
    arr = es.set_index("hadm_id")["arrival_transport"].reindex(hadm_ids).fillna("NO_ED")
    out = out.join(pd.get_dummies(_collapse_rare(arr, top=6), prefix="arrival", dtype=np.float32))
    out["has_ed_stay"] = np.asarray(hadm_ids.isin(es["hadm_id"]), dtype=np.float32)
    return out


def f_ed_vitals(adm, hadm_ids):
    es = _ed_stays(adm, hadm_ids)
    if es is None:
        return None
    v = _ed_events("vitalsign", ["stay_id", "charttime"] + ED_VITALS, es, dtype={"charttime": str, "pain": str})
    if v is None or v.empty:
        return None
    for c in ED_VITALS:
        v[c] = pd.to_numeric(v[c], errors="coerce")
    v.loc[v["pain"] > 10, "pain"] = np.nan
    g = v.sort_values("t").groupby("stay_id")
    last = g[ED_VITALS].last()
    last.columns = [f"edv_last_{c}" for c in last.columns]
    agg = pd.DataFrame({"edv_min_sbp": g["sbp"].min(), "edv_min_o2sat": g["o2sat"].min(),
                        "edv_max_heartrate": g["heartrate"].max(), "edv_max_temperature": g["temperature"].max(),
                        "edv_max_resprate": g["resprate"].max(), "edv_n": np.log1p(g.size())})
    out = _by_hadm(pd.concat([last, agg], axis=1), es, hadm_ids)
    out["edv_n"] = out["edv_n"].fillna(0.0)
    print(f"  [ed_vitals] измерения у {len(agg)} визитов")
    return out.astype(np.float32)


def f_ed_medrecon(adm, hadm_ids, top_drugs):
    """Домашние препараты из сверки в приёмном: совпадения с целевыми K, терапевтические классы, число."""
    es = _ed_stays(adm, hadm_ids)
    if es is None:
        return None
    mr = _ed_events("medrecon", ["stay_id", "name", "etcdescription"], es,
                    dtype={"name": str, "etcdescription": str})
    if mr is None or mr.empty:
        return None
    home = _target_matches(mr["name"], mr["stay_id"], top_drugs, "home_")
    cls = mr.dropna(subset=["etcdescription"])
    top = _vocab(cls.set_index("stay_id")["etcdescription"], "stay").value_counts().head(N_MED_CLASSES).index
    cls = cls[cls["etcdescription"].isin(top)]
    C = pd.crosstab(cls["stay_id"], cls["etcdescription"]).clip(upper=1).astype(np.float32)
    C.columns = [f"home_class_{c}" for c in C.columns]
    n = np.log1p(mr.groupby("stay_id").size()).rename("home_n_meds").to_frame()
    out = _by_hadm(pd.concat([home, C, n], axis=1), es, hadm_ids).fillna(0.0).astype(np.float32)
    hits = {c[5:]: f"{out.loc[out['home_n_meds'] > 0, c].mean():.0%}" for c in home.columns[:6]}
    print(f"  [ed_medrecon] сверка у {len(n)} визитов | доля с препаратом дома (первые 6): {hits}")
    return out


def f_ed_pyxis(adm, hadm_ids, top_drugs):
    """Что выдано пациенту в приёмном до среза: совпадения с целевыми K, top-N названий, число."""
    es = _ed_stays(adm, hadm_ids)
    if es is None:
        return None
    px = _ed_events("pyxis", ["stay_id", "charttime", "name"], es, dtype={"charttime": str, "name": str})
    if px is None or px.empty:
        return None
    given = _target_matches(px["name"], px["stay_id"], top_drugs, "ed_given_")
    nm = px["name"].fillna("").str.lower().str.strip()
    top = _vocab(pd.Series(nm.values, index=px["stay_id"].values), "stay").value_counts().head(N_PYXIS).index
    sel = nm.isin(top)
    T = pd.crosstab(px.loc[sel, "stay_id"], nm[sel]).clip(upper=1).astype(np.float32)
    T.columns = [f"ed_med_{c}" for c in T.columns]
    n = np.log1p(px.groupby("stay_id").size()).rename("ed_n_meds").to_frame()
    out = _by_hadm(pd.concat([given, T, n], axis=1), es, hadm_ids).fillna(0.0).astype(np.float32)
    print(f"  [ed_pyxis] выдачи у {len(n)} визитов до среза")
    return out


def f_ed_dx(adm, hadm_ids):
    es = _ed_stays(adm, hadm_ids)
    if es is None:
        return None
    dx = _ed_events("diagnosis", ["stay_id", "icd_code", "icd_version"], es, dtype={"icd_code": str})
    if dx is None or dx.empty:
        return None
    dx["code"] = dx["icd_version"].astype(str) + "_" + dx["icd_code"].str[:3]
    top = _vocab(dx.set_index("stay_id")["code"], "stay").value_counts().head(N_ED_DX).index
    dx = dx[dx["code"].isin(top)]
    B = pd.crosstab(dx["stay_id"], dx["code"]).clip(upper=1).astype(np.float32)
    B.columns = [f"ed_dx_{c}" for c in B.columns]
    return _by_hadm(B, es, hadm_ids).fillna(0.0).astype(np.float32)


# ============================================================
# 4. ПРОПУСКИ / ВЫБРОСЫ / ДОЗЫ (всё по train)
# ============================================================
def impute_and_clip(F, train_idx):
    F = F.copy()
    tr = F.iloc[train_idx]
    na_cols = [c for c in F.columns if F[c].isna().any()]
    flags = {f"{c}__missing": F[c].isna().astype(np.float32) for c in na_cols}
    for c in na_cols:
        med = tr[c].median()
        F[c] = F[c].fillna(0.0 if pd.isna(med) else med)
    cont = [c for c in F.columns if tr[c].nunique() > 2]
    q_lo, q_hi = tr[cont].quantile(0.005), tr[cont].quantile(0.995)
    F[cont] = F[cont].clip(lower=q_lo, upper=q_hi, axis=1)
    if flags:
        F = pd.concat([F, pd.DataFrame(flags, index=F.index)], axis=1)
    const = [c for c in F.columns if F[c].iloc[train_idx].nunique() <= 1]   # напр. анализ, которого нет ни у кого
    if const:
        print(f"[build] удалено постоянных признаков: {len(const)}")
        F = F.drop(columns=const)
    return F.astype(np.float32)


def finalize_doses(dose_df, y_class, train_idx, clip_q=DOSE_CLIP_Q):
    dose = dose_df.values.astype(np.float32)
    n, K = dose.shape
    y_reg = np.zeros((n, K), dtype=np.float32)
    dose_ok = np.zeros((n, K), dtype=np.uint8)     # 1 = назначен И доза наблюдалась (не импутирована)
    info = []
    for k in range(K):
        assigned = y_class[:, k] == 1
        tr_vals = dose[train_idx, k][assigned[train_idx] & ~np.isnan(dose[train_idx, k])]
        if len(tr_vals) == 0:
            med, cap = 1.0, float("inf")
        else:
            med = float(np.median(tr_vals))
            if med <= 0:
                med = float(tr_vals.mean()) if tr_vals.mean() > 0 else 1.0
            cap = float(np.quantile(tr_vals, clip_q))
        col = dose[:, k].copy()
        need_impute = assigned & np.isnan(col)
        dose_ok[:, k] = (assigned & ~np.isnan(col)).astype(np.uint8)
        col[need_impute] = med
        col = np.clip(col, 0.0, cap) / med
        col[~assigned] = 0.0
        y_reg[:, k] = col
        tr_pos = col[train_idx][dose_ok[train_idx, k] == 1]      # CV по наблюдённым дозам
        cv = float(tr_pos.std() / tr_pos.mean()) if len(tr_pos) > 1 and tr_pos.mean() > 0 else float("nan")
        info.append(dict(median=med, cap=cap, cv=cv,
                         impute_share=float(need_impute.sum() / max(assigned.sum(), 1))))
    return y_reg, dose_ok, info


# ============================================================
# 5. СБОРКА
# ============================================================
def make_split(admissions, hadm_ids):
    """Разбиение по пациентам. По умолчанию — случайное (GroupShuffleSplit, TEST_SIZE, SEED).
    TEMPORAL_TEST = 'YYYY - YYYY' (anchor_year_group MIMIC-IV): даты сдвинуты для каждого пациента, но его
    anchor_year соответствует реальному периоду anchor_year_group; оценка реального года госпитализации =
    начало периода + 1 + (год госпитализации − anchor_year) (середина трёхлетнего периода). Тест — пациенты из
    периода TEMPORAL_TEST, их госпитализации с оценкой >= начала периода; обучение — остальные пациенты, их
    госпитализации с оценкой < начала периода. Остальные госпитализации остаются в таблице истории (как прошлые)."""
    print("[build] split по пациентам...")
    a = admissions.drop_duplicates("hadm_id").set_index("hadm_id").reindex(hadm_ids)
    groups = a["subject_id"].values.astype(np.int64)
    if not TEMPORAL_TEST:
        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
        return (groups,) + tuple(next(gss.split(np.zeros(len(hadm_ids)), groups=groups)))
    pt = pd.read_csv(path_of("patients"), usecols=["subject_id", "anchor_year", "anchor_year_group"]).set_index(
        "subject_id").reindex(groups)
    start = int(TEMPORAL_TEST[:4])
    est = (pt["anchor_year_group"].str[:4].astype(float).values + 1
           + a["admittime"].astype(str).str[:4].astype(int).values - pt["anchor_year"].values)
    in_test = (pt["anchor_year_group"] == TEMPORAL_TEST).values
    test_idx = np.where(in_test & (est >= start))[0]
    train_idx = np.where(~in_test & (est < start))[0]
    print(f"[build] временное разбиение: тест — anchor_year_group {TEMPORAL_TEST} ({len(np.unique(groups[test_idx]))} "
          f"пациентов, {len(test_idx)} госпитализаций), обучение — до {start} ({len(np.unique(groups[train_idx]))} "
          f"пациентов, {len(train_idx)} госпитализаций); вне обеих частей {len(hadm_ids) - len(test_idx) - len(train_idx)}")
    return groups, train_idx, test_idx


def build_dataset():
    np.random.seed(SEED)
    patients, admissions, diagnoses = load_small_tables()
    top_drugs, presc, hadm_with_rx = load_prescriptions_topk(N_DRUGS, MIN_DRUG_FREQ, n_candidates=N_CANDIDATES)
    hadm_ids = pd.Index(sorted(set(hadm_with_rx) & set(admissions["hadm_id"])), name="hadm_id")
    print(f"[build] госпитализаций: {len(hadm_ids)} | препаратов: {len(top_drugs)}")

    print(f"[build] постановка: {TASK} | окно анализов {LAB_WINDOW_HOURS} ч, событий {EVENT_WINDOW_HOURS} ч, "
          f"метка до {LABEL_HI_HOURS if LABEL_HI_HOURS is not None else 'конца госпитализации'}, доза: {DOSE_MODE}")
    y_class_df, dose_df, y_full_df, dose_full_df, dominant_unit, unit_share = build_labels(
        presc, top_drugs, hadm_ids, admissions)

    groups, train_idx, test_idx = make_split(admissions, hadm_ids)
    y_class = y_class_df.values.astype(np.float32)
    global VOCAB_HADM, VOCAB_STAYS
    VOCAB_HADM = set(hadm_ids.values[train_idx].tolist())
    es = pd.read_csv(path_of("ed/edstays"), usecols=["hadm_id", "stay_id"]).dropna()
    VOCAB_STAYS = set(es.loc[es["hadm_id"].astype("int64").isin(VOCAB_HADM), "stay_id"].astype("int64").tolist())
    print(f"[build] словари признаков — по обучающей части: {len(VOCAB_HADM)} госпитализаций, "
          f"{len(VOCAB_STAYS)} ED-визитов")

    blocks, group_sizes = [], {}

    def add(name, df):
        if df is None:
            return
        df = df.reindex(hadm_ids)
        blocks.append(df)
        group_sizes[name] = int(df.shape[1])
        print(f"[features] {name:13s}: {df.shape[1]} признаков")

    G = FEATURE_GROUPS
    if G["demographics"]:
        add("demographics", f_demographics(admissions, patients, hadm_ids))
    if G["admission"]:
        add("admission", f_admission(admissions, hadm_ids))
    if G["prior_dx"]:
        add("prior_dx", f_prior_dx(admissions, diagnoses, hadm_ids, N_ICD_FEATURES))
    if G["prior_rx"]:
        # прошлые госпитализации — по полной госпитализации (это история, утечки нет)
        add("prior_rx", f_prior_rx(admissions, y_full_df, dose_full_df, top_drugs, hadm_ids, extra=HIST_DOSES))
    if PRE_ADMIT:
        P = PRE_ADMIT_DF["pre"].copy()
        P.columns = [f"pre_rx_{c}" for c in top_drugs]
        add("pre_admit", P)
    if HIST_AGG:
        add("hist_agg", f_hist_agg(admissions, y_full_df, dose_full_df, top_drugs, hadm_ids))
    if G["services"]:
        add("services", f_services(hadm_ids))
    if G["omr"]:
        add("omr", f_omr(admissions, hadm_ids))
    if G["labs"]:
        add("labs", f_labs(admissions, hadm_ids))
    if G.get("transfers"):
        add("transfers", f_transfers(admissions, hadm_ids))
    if G.get("micro"):
        add("micro", f_micro(admissions, hadm_ids))
    if G.get("poe"):
        add("poe", f_poe(admissions, hadm_ids))
    if G.get("ed_triage"):
        add("ed_triage", f_ed_triage(admissions, hadm_ids))
    if G.get("ed_vitals"):
        add("ed_vitals", f_ed_vitals(admissions, hadm_ids))
    if G.get("ed_medrecon"):
        add("ed_medrecon", f_ed_medrecon(admissions, hadm_ids, top_drugs))
    if G.get("ed_pyxis"):
        add("ed_pyxis", f_ed_pyxis(admissions, hadm_ids, top_drugs))
    if G.get("ed_dx"):
        add("ed_dx", f_ed_dx(admissions, hadm_ids))
    if G["current_dx"]:
        add("current_dx", f_current_dx(diagnoses, hadm_ids, N_ICD_FEATURES))
    if G["los"]:
        a = admissions.set_index("hadm_id").reindex(hadm_ids)
        add("los", pd.DataFrame({"los_days": (a["disch_s"] - a["admit_s"]) / 86400.0}, index=hadm_ids))

    F = pd.concat(blocks, axis=1)
    F.columns = [str(c) for c in F.columns]

    F = impute_and_clip(F, train_idx)
    X_raw = F.values.astype(np.float32)
    scaler = StandardScaler().fit(X_raw[train_idx])
    X = np.nan_to_num(scaler.transform(X_raw)).astype(np.float32)
    y_reg, dose_ok, dose_info = finalize_doses(dose_df, y_class, train_idx)

    hadm_arr = hadm_ids.values.astype(np.int64)
    arrays = dict(
        X_train=X[train_idx], X_test=X[test_idx],
        y_class_train=y_class[train_idx], y_class_test=y_class[test_idx],
        y_reg_train=y_reg[train_idx], y_reg_test=y_reg[test_idx],
        dose_ok_train=dose_ok[train_idx], dose_ok_test=dose_ok[test_idx],
        groups_train=groups[train_idx], groups_test=groups[test_idx],
        hadm_train=hadm_arr[train_idx], hadm_test=hadm_arr[test_idx],
    )
    if EXPORT_HISTORY:
        H = history_arrays(admissions, diagnoses, y_full_df, dose_full_df, hadm_ids)
        # таблица — по всем госпитализациям когорты (строки = hadm_all); индексы истории указывают в неё
        arrays.update(hadm_all=hadm_arr, hist_rx=H["hist_rx"], hist_dose=H["hist_dose"], hist_dx=H["hist_dx"],
                      hist_los=H["hist_los"],
                      hist_idx_train=H["hist_idx"][train_idx], hist_idx_test=H["hist_idx"][test_idx],
                      hist_gap_train=H["hist_gap"][train_idx], hist_gap_test=H["hist_gap"][test_idx])
        HIST_META["hist_dx_codes"] = H["hist_dx_codes"]
    meta = dict(
        top_drugs=top_drugs,
        feature_names=list(F.columns),
        feature_groups=group_sizes,
        dominant_unit={k: str(v) for k, v in dominant_unit.to_dict().items()},
        dominant_unit_share={k: float(v) for k, v in unit_share.to_dict().items()},
        dose_info=dict(zip(top_drugs, dose_info)),
        n_features=int(X.shape[1]),
        n_classes=len(top_drugs),
        n_admissions=len(hadm_ids),
        n_train_subjects=int(len(np.unique(groups[train_idx]))),
        n_test_subjects=int(len(np.unique(groups[test_idx]))),
        feature_config=FEATURE_GROUPS,
        lab_window_hours=list(LAB_WINDOW_HOURS),
        event_window_hours=list(EVENT_WINDOW_HOURS),
        poe_exclude_types=list(POE_EXCLUDE_TYPES),
        task=TASK,
        label_hi_hours=LABEL_HI_HOURS,
        dose_mode=DOSE_MODE,
        exclude_regex=EXCLUDE_REGEX,
        drug_aliases=DRUG_ALIASES,
        pre_admit=PRE_ADMIT, hist_agg=HIST_AGG, prior_dose_extra=PRIOR_DOSE_EXTRA, temporal_test=TEMPORAL_TEST,
        vocab="train",
        **HIST_META,
    )
    return arrays, meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASK_CONFIG), default=TASK)
    ap.add_argument("--out", default=None, help="имя выходного .npz (по умолчанию по постановке)")
    ap.add_argument("--no-ed-dx", action="store_true", help="абляция: без диагнозов ED-визита")
    ap.add_argument("--prior-dose-extra", action="store_true",
                    help="добавить первую и последнюю дозу прошлой госпитализации (prior_firstdose_X, prior_lastdose_X)")
    ap.add_argument("--pre-admit", action="store_true",
                    help="назначения до admittime -> признаки pre_rx_X; метка — только назначения в [0, label_hi] ч")
    ap.add_argument("--hist-agg", action="store_true", help="сводки истории по препарату (для деревьев)")
    ap.add_argument("--export-history", action="store_true",
                    help="сохранить последовательность прошлых госпитализаций (hist_*) для последовательной модели")
    ap.add_argument("--temporal-test", default=None,
                    help="временное разбиение: anchor_year_group теста, например '2017 - 2019'")
    ap.add_argument("--n-drugs", type=int, default=N_DRUGS, help="сколько самых частых препаратов предсказывать")
    ap.add_argument("--n-candidates", type=int, default=N_CANDIDATES,
                    help="сколько препаратов (по числу строк) рассматривать при отборе; нужно > --n-drugs")
    cli = ap.parse_args()
    apply_task(cli.task)
    if cli.out:
        OUT_PATH = cli.out
    N_DRUGS = cli.n_drugs
    N_CANDIDATES = max(cli.n_candidates, 2 * cli.n_drugs)
    PRIOR_DOSE_EXTRA = cli.prior_dose_extra
    PRE_ADMIT, HIST_AGG, EXPORT_HISTORY = cli.pre_admit, cli.hist_agg, cli.export_history
    TEMPORAL_TEST = cli.temporal_test
    if cli.no_ed_dx:
        FEATURE_GROUPS["ed_dx"] = False
    t0 = time.time()
    arrays, meta = build_dataset()
    yc_tr, yr_tr, yc_te, yr_te = (arrays[k] for k in ["y_class_train", "y_reg_train", "y_class_test", "y_reg_test"])

    print("\nПрепараты: единица | доля строк с ней | медиана дозы | импутация | CV дозы (train)")
    for d in meta["top_drugs"]:
        di = meta["dose_info"][d]
        flag = "  <- почти постоянная доза" if di["cv"] < 0.1 else ""
        print(f"  {d:36s} {meta['dominant_unit'].get(d, '?'):6s} "
              f"share={meta['dominant_unit_share'].get(d, float('nan')):.2f} "
              f"median={di['median']:<8.3g} imputed={di['impute_share']:6.2%} cv={di['cv']:.3f}{flag}")

    print(f"\nГруппы признаков: {meta['feature_groups']} (+ флаги пропусков) -> всего {meta['n_features']}")
    print(f"Госпитализаций: {meta['n_admissions']} | пациентов train/test: "
          f"{meta['n_train_subjects']}/{meta['n_test_subjects']}")
    print("X_train:", arrays["X_train"].shape, "| X_test:", arrays["X_test"].shape)
    print("Препаратов на госпитализацию (train):", round(float(yc_tr.sum(1).mean()), 2))

    assert (yr_tr[yc_tr == 0] == 0).all() and (yr_te[yc_te == 0] == 0).all(), "Ненулевые дозы у неназначенных!"
    assert np.isfinite(arrays["X_train"]).all() and np.isfinite(yr_tr).all(), "NaN/inf в данных"

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import save_dataset
    save_dataset(OUT_PATH, arrays, meta)
    print(f"\nOK: сохранено в {OUT_PATH} | n_features = {meta['n_features']} | "
          f"n_classes = {meta['n_classes']} | {(time.time() - t0) / 60:.1f} мин")
