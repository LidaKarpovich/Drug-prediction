"""
Текстовые признаки поверх готового датасета (без пересборки остального):

    python src/add_text_features.py --data data/ds8_adm24_300.npz --out data/ds9_adm24_300.npz --cc 32 [--notes]

--cc N     жалоба при поступлении (ED triage, chiefcomplaint) целиком: TF-IDF по словам (1–2) и символьным n-граммам
           (3–5) -> TruncatedSVD до N измерений (обучается только на train), стандартизация по train.
           Раньше жалоба шла как 40 самых частых слов (cc_*). Жалоба известна до поступления — утечки нет.
--notes    выписные эпикризы ПРОШЛЫХ госпитализаций (MIMIC-IV-Note, note/discharge): из раздела «Discharge
           Medications» самой свежей прошлой госпитализации (выписана до текущего поступления) с эпикризом —
           для каждого целевого препарата: был ли в списке выписки (note_rx_*) и доза (note_dose_*, log1p, в основной
           единице препарата); плюс note_has и note_gap (log1p дней). Эпикриз ТЕКУЩЕЙ госпитализации не используется.
Все массивы исходного датасета копируются; признаки дописываются в конец X, meta обновляется.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

import build_dataset as bd
from common import load_dataset, save_dataset

NOTE_GLOB = os.path.expanduser("~/physionet.org/files/mimic-iv-note/*/note/discharge.csv*")
_SEC_START = re.compile(r"discharge medications?\s*:", re.I)
_SEC_END = re.compile(r"\n\s*(discharge disposition|discharge diagnos[ie]s|facility|discharge condition|"
                      r"followup instructions|discharge instructions)\s*:", re.I)
_DOSE = re.compile(r"(\d+(?:\.\d+)?)\s*(mcg/hr?|mg|mcg|g|gm|unit|units|meq|ml|puff|puffs|drop|drops|tab|tablet|cap|"
                   r"capsule|appl|spray|patch|neb)\b", re.I)
_UNIT_MAP = {"gm": "g", "units": "unit", "puffs": "puff", "drops": "drop", "tablet": "tab", "capsule": "cap",
             "ptch": "patch", "spry": "spray", "mcg/hr": "mcg/h"}

# ---------------------------------------------------------------------------------------------------------------
# Сопоставление строк списка выписки с целевыми препаратами (версия 2, 20.11).
# Версия 1 искала ключ drug_key() как подстроку: 'ns' находился в 'insomnia', 'vitamin' — в 'multivitamin', 'milk' —
# в любом 'milk', а формы одного вещества (metoprolol tartrate / succinate xl) не различались.
# Версия 2:
#   * ключ ищется как отдельное слово: слева и справа не буква/цифра/дефис/косая черта, поэтому
#     'acetaminophen' не находится внутри 'oxycodone-acetaminophen';
#   * сначала ищутся длинные ключи, найденный кусок строки закрывается — короткие ключи по нему не ищутся;
#   * для части препаратов ключ задан вручную (торговые названия комбинаций, множественное число);
#   * препараты, которых не бывает в домашнем списке (растворы, «dwell», катетерные, в/в формы при наличии
#     пероральной, вазопрессоры, наркоз), не сопоставляются;
#   * несколько целевых препаратов с одним ключом: строка уходит той форме, чей признак в ней есть
#     (succinate/xl -> metoprolol succinate xl, odt -> ondansetron odt, ...); без признака — «основной» форме
#     (препараты группы без признака; при смеси в/в и не в/в — только не в/в), иначе — FALLBACK группы.
#     Синонимы (pantoprazole / pantoprazole sodium в одном пути введения, tramadol / tramadol (ultram)) получают
#     строку оба — в эпикризе их не различить.
# ---------------------------------------------------------------------------------------------------------------
PARSER_VERSION = 2
NOTE_EXCLUDE = {
    "1/2 ns", "d5ns", "d5lr", "ns (mini bag plus)", "potassium chl 20 meq / 1000 ml ns", "heparin dwell (1000 units/ml)",
    "lidocaine 1% (for picc/midline insertions)", "potassium chloride replacement (critical care and oncology)",
    "potassium chloride replacement (oncology)", "sodium citrate 4%", "alteplase (catheter clearance)",
    "yellow cadd cassette", "multivitamin iv", "tuberculin protein", "bupivacaine 0.1%", "propofol", "dexmedetomidine",
    "norepinephrine", "vasopressin", "phenylephrine", "oxytocin", "neostigmine", "acetaminophen iv", "ciprofloxacin iv",
    "albumin 25% (12.5g / 50ml)", "albumin 5% (12.5g / 250ml)", "albumin 5% (25g / 500ml)", "albumin 5%",
    "tetanus-diphtox-acellular pertuss (adacel)", "lidocaine 1%",
}
_K = {  # ключ-регулярка вместо drug_key()
    "milk of magnesia": r"milk of magnesia|magnesium hydroxide",
    "fish oil (omega 3)": r"fish oil|omega[- ]?3(?: fatty acids)?",
    "ferric gluconate": r"ferric gluconate|ferrlecit",
    "multivitamins": r"multi-?vitamins?|multivit",
    "multivitamins w/minerals": r"multi-?vitamins?|multivit",
    "vitamin d": r"vitamin d[23]?|cholecalciferol|ergocalciferol",
    "vitamin d3 (cholecalciferol)": r"vitamin d[23]?|cholecalciferol|ergocalciferol",
    "artificial tears": r"artificial tears?|lacri-?lube",
    "artificial tear ointment": r"artificial tears?|lacri-?lube",
    "artificial tears preserv. free": r"artificial tears?|lacri-?lube",
    "sulfameth/trimethoprim ds": r"sulfameth(?:oxazole)?[ /-]*trimethoprim|bactrim|smx[ /-]*tmp",
    "sulfameth/trimethoprim ss": r"sulfameth(?:oxazole)?[ /-]*trimethoprim|bactrim|smx[ /-]*tmp",
    "oxycodone-acetaminophen": r"oxycodone[ /-]*acetaminophen|percocet",
    "oxycodone-acetaminophen (5mg-325mg)": r"oxycodone[ /-]*acetaminophen|percocet",
    "acetaminophen-caff-butalbital": r"butalbital[ /-]*acetaminophen[ /-]*caff\w*|acetaminophen[ /-]*caff\w*[ /-]*"
                                     r"butalbital|fioricet",
    "dorzolamide 2%/timolol 0.5% ophth.": r"dorzolamide[ /-]*timolol|cosopt",
    "ipratropium-albuterol neb": r"ipratropium[ /-]*albuterol|albuterol[ /-]*ipratropium|duoneb|combivent",
    "fluticasone-salmeterol diskus (250/50)": r"fluticasone[ /-]*salmeterol|advair",
    "fluticasone-salmeterol diskus (500/50)": r"fluticasone[ /-]*salmeterol|advair",
    "fluticasone-salmeterol diskus (100/50)": r"fluticasone[ /-]*salmeterol|advair",
    "piperacillin-tazobactam": r"piperacillin[ /-]*tazobactam|zosyn",
    "ampicillin-sulbactam": r"ampicillin[ /-]*sulbactam|unasyn",
    "neomycin-polymyxin-bacitracin": r"neomycin[ /-]*polymyxin[ /-]*bacitracin|neosporin",
    "potassium chloride": r"potassium chloride|klor-?con|k-?dur|kcl",
    "potassium chloride (powder)": r"potassium chloride|klor-?con|k-?dur|kcl",
    "methylprednisolone sodium succ": r"methylprednisolone|solu-?medrol",
    "hydrocortisone na succ.": r"hydrocortisone",
}
_FORM = {  # признак формы в строке (для препаратов с общим ключом)
    "acetaminophen (liquid)": r"liquid|elixir|solution|suspension|syrup|\bml\b",
    "docusate sodium (liquid)": r"liquid|syrup|solution|\bml\b",
    "ondansetron odt": r"\bodt\b|disintegrat|dissolv",
    "oxycodone sr (oxycontin)": r"oxycontin|\bsr\b|\ber\b|\bcr\b|extended|controlled",
    "oxycodone liquid": r"liquid|solution|concentrate|\bml\b",
    "potassium chloride (powder)": r"powder|packet",
    "metoprolol succinate xl": r"succinate|\bxl\b|\ber\b|\btoprol|extended",
    "vancomycin oral liquid": r"\boral\b|\bpo\b|by mouth|capsule|liquid|solution",
    "morphine sr (ms contin)": r"contin|\bsr\b|\ber\b|\bcr\b|extended",
    "multivitamins w/minerals": r"mineral|centrum|theragran",
    "vitamin d3 (cholecalciferol)": r"\bd3\b|cholecalciferol",
    "albuterol 0.083% neb soln": r"\bneb|nebuliz|0\.083|inhalation solution|2\.5 ?mg",
    "albuterol inhaler": r"inhaler|\bhfa\b|\bmdi\b|puff|aerosol",
    "lidocaine 5% patch": r"patch|\b5 ?%",
    "lidocaine jelly 2% (glydo)": r"jelly|\bgel\b",
    "lidocaine jelly 2% (urojet)": r"jelly|\bgel\b",
    "lidocaine viscous 2%": r"viscous|swish|\bml\b",
    "fentanyl patch": r"patch|transdermal|mcg/hr?|duragesic",
    "ipratropium bromide neb": r"\bneb|nebuliz|inhalation solution|0\.02",
    "ipratropium bromide mdi": r"\bmdi\b|inhaler|\bhfa\b|puff|aerosol",
    "oxycodone-acetaminophen (5mg-325mg)": r"5 ?mg?[ -]*325|5-325",
    "fluticasone propionate nasal": r"nasal|spray|nostril|flonase",
    "fluticasone propionate 110mcg": r"\b110\b|\bhfa\b|inhal|puff|flovent|\bmdi\b|aerosol",
    "nicotine patch": r"patch|transdermal|/24 ?h",
    "nicotine polacrilex": r"polacrilex|\bgum\b|lozenge",
    "nitroglycerin sl": r"\bsl\b|sublingual|0\.4 ?mg",
    "isosorbide mononitrate (extended release)": r"mononitrate|imdur|\ber\b|extended",
    "isosorbide dinitrate": r"dinitrate|isordil",
    "guaifenesin er": r"\ber\b|extended|mucinex|600 ?mg|1200 ?mg",
    "sulfameth/trimethoprim ds": r"\bds\b|double|800",
    "sulfameth/trimethoprim ss": r"\bss\b|single|400 ?mg",
    "fluticasone-salmeterol diskus (250/50)": r"250",
    "fluticasone-salmeterol diskus (500/50)": r"500",
    "fluticasone-salmeterol diskus (100/50)": r"100",
    "artificial tear ointment": r"ointment|\boint\b|lacri-?lube",
    "artificial tears preserv. free": r"preserv|\bpf\b",
    "diltiazem extended-release": r"\ber\b|\bxr\b|\bxt\b|\bcd\b|\bsr\b|\bla\b|extended|cartia|tiazac|24 ?h",
    "olanzapine (disintegrating tablet)": r"\bodt\b|disintegrat|zydis",
    "bupropion (sustained release)": r"\bsr\b|\bxl\b|\ber\b|sustained|extended",
}
_FALLBACK = {  # ключ группы -> препарат, если ни признака формы, ни «основной» формы
    "albuterol": "albuterol inhaler", "lidocaine": "lidocaine 5% patch", "ipratropium": "ipratropium bromide mdi",
    "fluticasone": "fluticasone propionate nasal", "nicotine": "nicotine patch",
    "sulfameth/trimethoprim": "sulfameth/trimethoprim ds", "fluticasone-salmeterol": "fluticasone-salmeterol diskus (250/50)",
}


class NoteMatcher:
    """Сопоставляет строки раздела «Discharge Medications» с целевыми препаратами (версия 2, см. выше)."""

    def __init__(self, drugs, dominant_unit):
        self.drugs = drugs
        self.units = [_UNIT_MAP.get(u, u) for u in
                      [(dominant_unit.get(dr) or "?|").split("|")[0].strip().lower() for dr in drugs]]
        route = [((dominant_unit.get(dr) or "|").split("|") + [""])[1] for dr in drugs]
        groups = {}
        for k, dr in enumerate(drugs):
            if dr in NOTE_EXCLUDE:
                continue
            key_re = _K.get(dr) or r"\s+".join(map(re.escape, bd.drug_key(dr).split()))
            groups.setdefault(key_re, []).append(k)
        self.groups = []                                   # (regex, члены, {член: признак}, основные, fallback)
        for key_re, mem in sorted(groups.items(), key=lambda t: -len(t[0])):
            forms = {k: re.compile(_FORM[drugs[k]]) for k in mem if drugs[k] in _FORM and len(mem) > 1}
            base = [k for k in mem if k not in forms]
            if len({route[k] == "IV" for k in base}) > 1:  # смесь в/в и не в/в без признака -> не в/в
                base = [k for k in base if route[k] != "IV"]
            fb = _FALLBACK.get(bd.drug_key(drugs[mem[0]]))
            fb = [drugs.index(fb)] if fb in drugs and not base else []
            rx = re.compile(r"(?<![a-z0-9/-])(?:" + key_re + r")(?![a-z0-9/-])")
            self.groups.append((rx, mem, forms, base, fb))

    def dose(self, k, text):
        for mm in _DOSE.finditer(text):
            u = _UNIT_MAP.get(mm.group(2).lower(), mm.group(2).lower())
            if u == self.units[k]:
                return float(mm.group(1)), u
        return None, None

    def match(self, section):
        """-> {k: (строка, доза или None)}: для каждого найденного препарата — первая строка с ним."""
        out = {}
        for line in (l.strip() for l in section.split("\n")):
            if not line:
                continue
            masked = line
            for rx, mem, forms, base, fb in self.groups:
                m = rx.search(masked)
                if not m:
                    continue
                masked = masked[:m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
                tail = line[m.start():]
                hit = [k for k, f in forms.items() if f.search(tail)]
                for k in hit or base or fb:
                    if k not in out:
                        out[k] = (line, self.dose(k, tail)[0])
        return out


def standardize(tr, te):
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    return ((tr - mu) / sd).astype(np.float32), ((te - mu) / sd).astype(np.float32)


def cc_features(d, n_dims):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from scipy.sparse import hstack

    es = pd.read_csv(bd.path_of("ed/edstays"), usecols=["hadm_id", "stay_id", "intime"], dtype={"intime": str})
    es = es.dropna(subset=["hadm_id"]).copy()
    es["hadm_id"] = es["hadm_id"].astype("int64")
    es = es.sort_values("intime").drop_duplicates("hadm_id", keep="last")     # как в build_dataset._ed_stays
    tg = pd.read_csv(bd.path_of("ed/triage"), usecols=["stay_id", "chiefcomplaint"], dtype={"chiefcomplaint": str})
    txt = es.merge(tg.drop_duplicates("stay_id"), on="stay_id", how="left").set_index("hadm_id")["chiefcomplaint"]
    t_tr = txt.reindex(d["hadm_train"]).fillna("").str.lower().values
    t_te = txt.reindex(d["hadm_test"]).fillna("").str.lower().values
    print(f"[cc] жалоба есть: train {np.mean(t_tr != ''):.3f}, test {np.mean(t_te != ''):.3f}; примеры: {list(t_tr[:5])}")
    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=30000, sublinear_tf=True)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=10, max_features=30000, sublinear_tf=True)
    A_tr = hstack([vw.fit_transform(t_tr), vc.fit_transform(t_tr)]).tocsr()
    A_te = hstack([vw.transform(t_te), vc.transform(t_te)]).tocsr()
    svd = TruncatedSVD(n_dims, random_state=0)
    Z_tr, Z_te = svd.fit_transform(A_tr), svd.transform(A_te)
    print(f"[cc] словарь {A_tr.shape[1]}, SVD {n_dims}: объяснённая дисперсия {svd.explained_variance_ratio_.sum():.3f}")
    Z_tr, Z_te = standardize(Z_tr, Z_te)
    return Z_tr, Z_te, [f"cctext_{i}" for i in range(n_dims)]


def parse_med_section(text):
    m = _SEC_START.search(text or "")
    if not m:
        return None
    rest = text[m.end():]
    e = _SEC_END.search(rest)
    return (rest[:e.start()] if e else rest[:4000]).lower()


def parse_notes(d, path):
    """Разбор раздела выписки всех нужных эпикризов -> (hadm -> строка, RX uint8 (n, K), DS log1p-доза (n, K)).
    Кэш в ~/mimic_cache (разбор ~15 мин)."""
    meta = d["meta"]
    drugs = meta["top_drugs"]
    import hashlib
    h = hashlib.md5(("|".join(drugs) + path + str(os.path.getsize(path))).encode()).hexdigest()[:8]
    cache = os.path.join(bd.CACHE_DIR, f"notes_meds_{h}.npz" if PARSER_VERSION == 1 else
                         f"notes_meds_v{PARSER_VERSION}_{h}.npz")
    if os.path.exists(cache):
        c = np.load(cache)
        print(f"[notes] кэш {cache}")
        return {int(x): i for i, x in enumerate(c["hadm"])}, c["RX"], c["DS"]
    print(f"[notes] {path}", flush=True)
    nm = NoteMatcher(drugs, meta["dominant_unit"])
    need = set(d["hadm_all"].tolist())
    rows = []
    for ch in pd.read_csv(path, usecols=["hadm_id", "text"], dtype={"text": str}, chunksize=20000,
                          encoding_errors="replace"):
        ch = ch[ch["hadm_id"].isin(need)]
        for h, t in zip(ch["hadm_id"].values, ch["text"].values):
            sec = parse_med_section(t)
            if sec is None:
                continue
            rx = np.zeros(len(drugs), np.uint8)
            dose = np.zeros(len(drugs), np.float32)
            for k, (_, v) in nm.match(sec).items():
                rx[k] = 1
                if v is not None:
                    dose[k] = np.log1p(v)
            rows.append((int(h), rx, dose))
        print(f"  эпикризов с разделом лекарств: {len(rows)}", end="\r", flush=True)
    print()
    idx = {h: i for i, (h, _, _) in enumerate(rows)}
    RX = np.stack([r[1] for r in rows])
    DS = np.stack([r[2] for r in rows])
    print(f"[notes] в среднем целевых препаратов в списке выписки: {RX.sum(1).mean():.2f}; доза распознана у "
          f"{(DS > 0).sum() / max(RX.sum(), 1):.3f} совпадений")
    np.savez_compressed(cache, hadm=np.array([r[0] for r in rows], np.int64), RX=RX, DS=DS.astype(np.float16))
    return idx, RX, DS


def note_hist_arrays(d, path):
    """--notes-hist: список выписки по КАЖДОЙ госпитализации таблицы истории (строки hadm_all) — для энкодера
    истории: hist_note_rx (n_all, K), hist_note_dose (log1p, 0 = нет/не распознана), hist_note_has (n_all)."""
    idx, RX, DS = parse_notes(d, path)
    r = np.array([idx.get(int(h), -1) for h in d["hadm_all"]])
    ok = r >= 0
    K = RX.shape[1]
    nrx = np.zeros((len(r), K), np.uint8)
    nds = np.zeros((len(r), K), np.float16)
    nrx[ok], nds[ok] = RX[r[ok]], DS[r[ok]]
    print(f"[notes-hist] эпикриз есть у {ok.mean():.3f} госпитализаций таблицы истории")
    return dict(hist_note_rx=nrx, hist_note_dose=nds, hist_note_has=ok.astype(np.uint8))


def note_features(d, path):
    drugs = d["meta"]["top_drugs"]
    idx, RX, DS = parse_notes(d, path)
    DS = DS.astype(np.float32)
    out = {}
    for split in ("train", "test"):
        hi, gap = d[f"hist_idx_{split}"], d[f"hist_gap_{split}"]
        n = len(hi)
        rx = np.zeros((n, len(drugs)), np.float32)
        ds = np.zeros((n, len(drugs)), np.float32)
        has = np.zeros(n, np.float32)
        g = np.zeros(n, np.float32)
        for j in range(hi.shape[1]):                       # 0 = самая свежая прошлая госпитализация
            free = has == 0
            v = hi[:, j]
            ok = free & (v >= 0)
            hadm = d["hadm_all"][np.clip(v, 0, None)]
            r = np.array([idx.get(int(h), -1) for h in hadm])
            ok &= r >= 0
            rx[ok], ds[ok] = RX[r[ok]], DS[r[ok]]
            has[ok], g[ok] = 1.0, np.log1p(np.clip(gap[ok, j], 0, None))
        print(f"[notes] {split}: есть эпикриз прошлой госпитализации у {has.mean():.3f}")
        out[split] = np.hstack([rx, ds, has[:, None], g[:, None]])
    names = [f"note_rx_{dr}" for dr in drugs] + [f"note_dose_{dr}" for dr in drugs] + ["note_has", "note_gap"]
    keep = out["train"].std(0) > 0
    return out["train"][:, keep], out["test"][:, keep], [nm for nm, k in zip(names, keep) if k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cc", type=int, default=0)
    ap.add_argument("--notes", action="store_true")
    ap.add_argument("--notes-hist", action="store_true", help="список выписки по каждой прошлой госпитализации (для --history)")
    ap.add_argument("--notes-path", default=None)
    a = ap.parse_args()
    d = load_dataset(a.data)
    meta = d.pop("meta")
    add_tr, add_te, names, groups = [], [], [], {}
    if a.cc:
        tr, te, nm = cc_features(d, a.cc)
        add_tr.append(tr), add_te.append(te), names.extend(nm)
        groups["cc_text"] = len(nm)
    if a.notes:
        path = a.notes_path or sorted(glob.glob(NOTE_GLOB))[0]
        tr, te, nm = note_features(dict(d, meta=meta), path)
        add_tr.append(tr), add_te.append(te), names.extend(nm)
        groups["notes"] = len(nm)
    if a.notes_hist:
        path = a.notes_path or sorted(glob.glob(NOTE_GLOB))[0]
        d.update(note_hist_arrays(dict(d, meta=meta), path))
    d["X_train"] = np.hstack([d["X_train"]] + add_tr).astype(np.float32)
    d["X_test"] = np.hstack([d["X_test"]] + add_te).astype(np.float32)
    meta["feature_names"] = list(meta["feature_names"]) + names
    meta["n_features"] = len(meta["feature_names"])
    meta.setdefault("feature_groups", {}).update(groups)
    meta["text_features"] = dict(cc=a.cc, notes=bool(a.notes), notes_hist=bool(a.notes_hist))
    save_dataset(a.out, d, meta)
    print(f"+{len(names)} признаков -> {meta['n_features']} | {a.out}")


if __name__ == "__main__":
    main()
