"""EVS Trend File (ZA7503), ОДНА країна: калькулятор релігійності.
Запуск (з кореня репозиторію): python analysis/evs_calc.py data/ZA7503_v3-0-0.sav
Результат: results/cohort_wave_table.csv, results/backcast.csv, docs/results.json, docs/results.js"""
import os, sys, json
import numpy as np, pandas as pd, pyreadstat, statsmodels.api as sm

# ============ СТАЛІ (змінюй тут) ============
COUNTRY = (380, "Італія")          # ← єдина країна: (код S003, назва). Змінюється лише тут
COUNTRIES = dict([COUNTRY])
SCENARIOS = {          # множник кроку між когортами для НОВИХ когорт (після останньої спостереженої)
    "low":  1.5,       # спад швидший за спостережений тренд
    "base": 1.0,       # тренд між останніми спостереженими когортами триває
    "high": 0.0,       # спад зупиняється на останній спостереженій когорті
}
N_TREND_COHORTS = 3                # скільки останніх когорт задають «тренд»
FORECAST_YEARS = range(2020, 2051)
WEIGHT_VAR = "S017"                # перевір у кодбуці, чи це потрібна вага
TOPCODED = {5: 1937}               # хвиля: рік народження = «цей рік і раніше». Перевір X002 у кодбуці
ATTEND_MAX_CODE = 2                # «регулярно» = F028 ≤ 2 (раз на тиждень і частіше)
FIRST_COHORT = 1910                # старші когорти об'єднано з 1910-ми
MIN_AGE, MAX_AGE, AGE_BAND = 18, 90, 5
MIN_COHORT_N = 30                  # менші крайні когорти зливаються із сусідньою (у моделі)
MIN_CELL_N = 30                    # клітинки когорта×хвиля з меншим n відкидаються (у таблиці)
SMALL_EDGE_N = 60                  # крайня когорта з меншим n → попередження
MIN_SPREAD_PP = 0.5                # якщо сценарії розходяться менше (п.п.) → «збігаються»
AGE_STRUCTURE_WAVE = 5             # вікова структура населення береться з цієї хвилі
OUT_DIR = "results"
JSON_PATH = "docs/results.json"    # ті самі дані у JSON
JS_PATH = "docs/results.js"        # цей файл підключає калькулятор docs/index.html (працює і без сервера)
# ============================================

DIMS = {  # ключ: (назва, змінна, валідна відповідь, «так»)
    "god":    ("Віра в Бога", "F050", lambda s: s.isin([0, 1]), lambda s: s == 1),
    "belong": ("Належність до конфесії", "F024", lambda s: s.isin([0, 1]), lambda s: s == 1),
    "attend": ("Відвідування служб щонайменше раз на тиждень", "F028", lambda s: s.between(1, 8), lambda s: s <= ATTEND_MAX_CODE),
}
COLS = ["S002EVS", "S003", WEIGHT_VAR, "S020", "X002", "F024", "F028", "F050"]
CAVEATS = [
    "Модель «вік + когорта»: ефект періоду не виділено, його поглинають вік і когорти.",
    "Вікова структура 2020–2050 = структура вибірки останньої хвилі; демографічного прогнозу немає.",
    "Нові когорти — екстраполяція без даних; сценарії це припущення, а не прогноз.",
    "Діапазон = розбіжність сценаріїв ± MAE back-cast; це не довірчий інтервал.",
    "Back-cast спирається на 1–3 точки порівняння: MAE оцінено дуже грубо.",
    "Рік народження в обрізаних хвилях (TOPCODED) виключено з навчання; перевір X002 у кодбуці.",
    "S017 в Італії 1999 р. відсутня (закодовано 1): ця хвиля не зважена (кодбук, розд. 5.3). Специфічно для Італії; для іншої країни перевір розд. 5.3.",
    "F024 у 1981 р. розраховано з F025 (перевір у кодбуці): порівнянність із пізнішими хвилями обмежена.",
]
expit = lambda x: 1 / (1 + np.exp(-x))

def merge_small(coh):  # зливає крайні когорти з n < MIN_COHORT_N із сусідньою
    while True:
        vc = coh.value_counts().sort_index()
        if len(vc) > 2 and vc.iloc[0] < MIN_COHORT_N: coh = coh.replace(vc.index[0], vc.index[1])
        elif len(vc) > 2 and vc.iloc[-1] < MIN_COHORT_N: coh = coh.replace(vc.index[-1], vc.index[-2])
        else: return coh

def prep(df):
    """Повертає (c, d): c — усі дорослі з вагою>0 (для вікової структури), d — вибірка для навчання."""
    c = df[df.S003 == COUNTRY[0]].copy()
    c["age"] = c.S020 - c.X002
    c = c[(c.X002 > 0) & (c.age >= MIN_AGE) & (c[WEIGHT_VAR] > 0)].copy()
    # Нормалізація ваг у межах хвилі (середнє = 1). Рахується після відсіву w=0 — припущення.
    c["w"] = c[WEIGHT_VAR] / c.groupby("S002EVS")[WEIGHT_VAR].transform("mean")
    c["coh"] = ((c.X002 // 10) * 10).clip(lower=FIRST_COHORT)
    d = c.copy()
    for wv, yr in TOPCODED.items(): d = d[~((d.S002EVS == wv) & (d.X002 == yr))]
    return c, d

def age_structure(c):  # частки 5-річних вікових груп в останній хвилі (нормалізовані ваги)
    last = c[c.S002EVS == AGE_STRUCTURE_WAVE]
    nb = (MAX_AGE - MIN_AGE) // AGE_BAND + 1
    band = ((last.age - MIN_AGE) // AGE_BAND).clip(upper=nb - 1).astype(int)
    w = np.bincount(band, weights=last.w, minlength=nb)
    return w / w.sum()

def valid_rows(d, dim):
    _, var, valid, yes = DIMS[dim]
    v = d[valid(d[var])].copy(); v["y"] = yes(v[var]).astype(float)
    return v

def fit_model(d, dim):
    v = valid_rows(d, dim)
    raw = v.coh.value_counts().sort_index()
    v["coh"] = merge_small(v["coh"]); labels = sorted(v.coh.unique())
    X = pd.DataFrame({f"c{k}": (v.coh == k).astype(float) for k in labels[1:]}, index=v.index)
    X["age"], X["age2"] = v.age / 10, (v.age / 10) ** 2
    m = sm.GLM(v.y, sm.add_constant(X, has_constant="add"), family=sm.families.Binomial(), freq_weights=v.w).fit()
    eff = np.array([0.0] + [m.params[f"c{k}"] for k in labels[1:]])
    step = float(np.diff(eff)[-N_TREND_COHORTS:].mean()) if len(eff) > 1 else 0.0
    return dict(m=m, labels=np.array(labels), eff=eff, step=step, raw=raw)

def predict(mod, dec, age, mult):
    """Логіт для масивів: десятиліття народження, вік. Когорти поза навчанням: eff_last + mult·step·k."""
    last, p = mod["labels"][-1], mod["m"].params
    i = np.maximum(np.searchsorted(mod["labels"], dec, side="right") - 1, 0)
    eff = mod["eff"][i] + np.where(dec > last, mult * mod["step"] * (dec - last) / 10, 0.0)
    return expit(p["const"] + eff + p["age"] * age / 10 + p["age2"] * (age / 10) ** 2)

def project(mod, wband, mult):
    a = np.arange(MIN_AGE, MAX_AGE + 1); w = wband[(a - MIN_AGE) // AGE_BAND] / AGE_BAND
    return [round(100 * float((w * predict(mod, (Y - a) // 10 * 10, a, mult)).sum()), 1) for Y in FORECAST_YEARS]

def wilson(p, n, z=1.96):  # 95% інтервал Вілсона; n = ефективний обсяг вибірки (Kish)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)

def cohort_wave_table(d, dim):  # зважена частка, 95% ДІ, n; клітинки n < MIN_CELL_N відкинуто
    rows = []
    for (wv, coh), g in valid_rows(d, dim).groupby(["S002EVS", "coh"]):
        if len(g) < MIN_CELL_N: continue
        p = np.average(g.y, weights=g.w); neff = g.w.sum() ** 2 / (g.w ** 2).sum()
        lo, hi = wilson(p, neff)
        rows.append(dict(dim=dim, wave=int(wv), year=int(g.S020.median()), cohort=int(coh), n=len(g),
                         share=round(100 * p, 1), ci_lo=round(100 * lo, 1), ci_hi=round(100 * hi, 1)))
    return rows

def backcast(d, dim):
    """Для хвилі W із ≥2 попередніми: навчання лише на хвилях <W, прогноз частки у W для фактичних
    віків і когорт респондентів W; нові когорти — за правилом «base». Порівняння з наївним (хвиля W-1)."""
    waves = sorted(valid_rows(d, dim).S002EVS.unique()); rows = []
    for i, W in enumerate(waves):
        if i < 2: continue
        mod = fit_model(d[d.S002EVS < W], dim)
        t, prev = valid_rows(d[d.S002EVS == W], dim), valid_rows(d[d.S002EVS == waves[i - 1]], dim)
        pred = np.average(predict(mod, t.coh.values, t.age.values, SCENARIOS["base"]), weights=t.w)
        obs, naive = np.average(t.y, weights=t.w), np.average(prev.y, weights=prev.w)
        em, en = 100 * (pred - obs), 100 * (naive - obs)
        rows.append(dict(dim=dim, wave=int(W), year=int(t.S020.median()), observed=round(100 * obs, 1),
                         model=round(100 * pred, 1), naive=round(100 * naive, 1), err_model_pp=round(em, 1),
                         err_naive_pp=round(en, 1), closer="модель" if abs(em) < abs(en) else "наївна"))
    return rows

def make_flags(proj, mod, n_waves, bc):
    f, last = [], {k: v[-1] for k, v in proj.items()}
    if n_waves < 3: f.append(f"лише {n_waves} хвилі: back-cast неможливий")
    if mod["step"] > 0: f.append(f"step={mod['step']:.3f} > 0: когортний тренд зростає; «low» (×{SCENARIOS['low']}) дасть зростання, а не спад")
    if not last["low"] <= last["base"] <= last["high"]: f.append("порядок сценаріїв порушено: low ≤ base ≤ high не виконується")
    if max(last.values()) - min(last.values()) < MIN_SPREAD_PP: f.append("сценарії збігаються (розбіжність < MIN_SPREAD_PP)")
    if mod["raw"].iloc[0] < SMALL_EDGE_N or mod["raw"].iloc[-1] < SMALL_EDGE_N:
        f.append(f"дуже малі крайні когорти (n={int(mod['raw'].iloc[0])} та {int(mod['raw'].iloc[-1])})")
    if set(mod["labels"]) != set(mod["raw"].index): f.append("крайні когорти злито з сусідніми (MIN_COHORT_N)")
    if bc and np.mean([abs(r["err_model_pp"]) for r in bc]) > np.mean([abs(r["err_naive_pp"]) for r in bc]):
        f.append("back-cast: модель у середньому гірша за наївну")
    return f

def build(df):
    c, d = prep(df); wband = age_structure(c); res, bc_all, tab = {}, [], []
    for dim, (label, *_ ) in DIMS.items():
        mod, bc = fit_model(d, dim), backcast(d, dim)
        proj = {sc: project(mod, wband, mult) for sc, mult in SCENARIOS.items()}
        mae = float(np.mean([abs(r["err_model_pp"]) for r in bc])) if bc else 0.0  # без back-cast → 0 (див. flags)
        lo = np.min([proj[s] for s in proj], axis=0) - mae; hi = np.max([proj[s] for s in proj], axis=0) + mae
        v = valid_rows(d, dim); flags = make_flags(proj, mod, v.S002EVS.nunique(), bc)
        if not bc: flags.append("немає back-cast: діапазон не розширено на MAE")
        res[dim] = dict(label=label, step=round(mod["step"], 3), mae_backcast=round(mae, 2), proj=proj,
                        proj_lo=[round(float(x), 1) for x in np.clip(lo, 0, 100)],
                        proj_hi=[round(float(x), 1) for x in np.clip(hi, 0, 100)], flags=flags,
                        obs=[dict(year=int(g.S020.median()), p=round(100 * np.average(g.y, weights=g.w), 1), n=len(g))
                             for _, g in v.groupby("S002EVS")])
        bc_all += bc; tab += cohort_wave_table(d, dim)
    return res, pd.DataFrame(bc_all), pd.DataFrame(tab)

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/ZA7503_v3-0-0.sav"
    df, _ = pyreadstat.read_sav(path, usecols=COLS, apply_value_formats=False, encoding="latin1")
    res, bc, tab = build(df); os.makedirs(OUT_DIR, exist_ok=True)
    tab.to_csv(f"{OUT_DIR}/cohort_wave_table.csv", index=False); bc.to_csv(f"{OUT_DIR}/backcast.csv", index=False)
    data = {"country": COUNTRY[1], "years": list(FORECAST_YEARS), "scenarios": SCENARIOS, "caveats": CAVEATS, "data": res}
    os.makedirs(os.path.dirname(JSON_PATH), exist_ok=True)
    json.dump(data, open(JSON_PATH, "w", encoding="utf-8"), ensure_ascii=False)
    open(JS_PATH, "w", encoding="utf-8").write("window.RESULTS = " + json.dumps(data, ensure_ascii=False) + ";\n")
    print(f"\n=== {COUNTRY[1]}: back-cast ===\n{bc.to_string(index=False)}")
    for dim, r in res.items():
        b = bc[bc.dim == dim]
        print(f"\n[{dim}] MAE модель={r['mae_backcast']} п.п., наївна={b.err_naive_pp.abs().mean():.2f} п.п.; "
              f"модель краща у {int((b.closer == 'модель').sum())} з {len(b)}")
        for fl in r["flags"]: print("  ⚠", fl)
