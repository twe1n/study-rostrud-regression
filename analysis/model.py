import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import patsy
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit
from matplotlib.ticker import PercentFormatter
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _common import AGE_ORDER, EDU_ORDER, FORMULA, save, wagg

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
plt.rcParams["font.family"] = "DejaVu Sans"

PARQUET = r"analysis/modeling.parquet"
CELLS = r"analysis/cells.pkl"
EDU_LABELS = ["Нач.", "Осн. общ.", "Ср. общ.", "СПО", "Высшее", "Другое", "Не ук."]
MODEL_NAMES = {"WLS": "МНК (WLS)", "Ridge": "Ridge", "Lasso": "Lasso",
               "RandomForest": "Случайный лес", "Baseline(mean)": "Константа (среднее)"}


def wavg(x, w):
    return float(np.average(x, weights=w))


def metrics(y, pred, w=None, prefix=""):
    e = y - pred
    d = {"r2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
         "rmse": float(np.sqrt((e ** 2).mean())),
         "mae": float(np.abs(e).mean())}
    if w is not None:
        d["r2_w"] = 1 - (w * e ** 2).sum() / (w * (y - wavg(y, w)) ** 2).sum()
        d["rmse_w"] = float(np.sqrt(np.average(e ** 2, weights=w)))
        d["mae_w"] = float(np.average(np.abs(e), weights=w))
    return {prefix + k: v for k, v in d.items()}


def fmt(d):
    return ", ".join(f"{k}={v:.4f}" for k, v in d.items())


def fit_eval(df_tr, df_te, target="share_emp", weighted=True, formula=FORMULA, beta=False):
    tr2, te2 = df_tr.copy(), df_te.copy()
    tr2["_t"] = tr2[target]
    te2["_t"] = te2[target]
    f = formula.replace("share_emp", "_t")
    yd, X = patsy.dmatrices(f, tr2, return_type="dataframe")
    y = np.asarray(yd).ravel()
    w = tr2.n_files.to_numpy()
    if beta:
        m = sm.GLM(np.clip(y, 1e-6, 1 - 1e-6), X, family=sm.families.Binomial(),
                   freq_weights=w).fit(maxiter=100)
    else:
        m = (sm.WLS(y, X, weights=w) if weighted else sm.OLS(y, X)).fit()
    Xt = patsy.build_design_matrices([X.design_info], te2, return_type="dataframe")[0]
    pred = np.asarray(m.predict(Xt))
    yt = te2[target].to_numpy()
    wt = te2.n_files.to_numpy()
    if target == "logit_share":
        pred, yt = expit(pred), expit(yt)
    return m, metrics(yt, pred, wt)


c = pd.read_parquet(PARQUET)
c["year_num"] = c["year"].astype(int).astype(float)
tr = c[c.period == "train"].copy()
te = c[c.period == "test"].copy()
print(f"train={len(tr):,}; test={len(te):,}")

yd, X_tr = patsy.dmatrices(FORMULA, tr, return_type="dataframe")
y_tr = np.asarray(yd).ravel()
X_te = patsy.build_design_matrices([X_tr.design_info], te, return_type="dataframe")[0]
y_te = te.share_emp.to_numpy()
w_tr = tr.n_files.to_numpy()
w_te = te.n_files.to_numpy()
print(f"дизайн-матрица: {X_tr.shape}")

RES = {}
wls = sm.WLS(y_tr, X_tr, weights=w_tr).fit()
pred_tr = wls.predict(X_tr)
pred_wls = wls.predict(X_te)
print(f"\nМНК (WLS): R2_train={wls.rsquared:.4f}; R2_adj={wls.rsquared_adj:.4f}; "
      f"F={wls.fvalue:,.0f}; p={wls.f_pvalue:.3g}")
RES["WLS"] = metrics(y_te, pred_wls, w_te, "test_")
print("тест: " + fmt(RES["WLS"]))

resid = y_tr - pred_tr
bp = sm.stats.diagnostic.het_breuschpagan(resid, X_tr)
print(f"Breusch-Pagan: LM={bp[0]:.1f}; p={bp[1]:.3g}")
jb = stats.jarque_bera(resid)
print(f"Jarque-Bera: JB={jb.statistic:,.0f}; p={jb.pvalue:.3g}")
print(f"асимметрия остатков={stats.skew(resid):.3f}; эксцесс={stats.kurtosis(resid):.3f}; "
      f"доля |ост.|>0.2={np.mean(np.abs(resid) > 0.2):.3f}")
try:
    reset = sm.stats.linear_reset(wls, power=2, test_type="fitted")
    print(f"RESET: F={reset.statistic:.2f}; p={reset.pvalue:.3g}")
except Exception as e:
    print(f"RESET: не выполнен ({e})")

groups = tr.region.to_numpy()
ridge = make_pipeline(StandardScaler(), Ridge(random_state=42))
grid_r = GridSearchCV(ridge, {"ridge__alpha": np.logspace(-2, 3, 12)}, cv=GroupKFold(n_splits=5),
                      scoring="neg_root_mean_squared_error", n_jobs=1)
grid_r.fit(X_tr, y_tr, groups=groups, ridge__sample_weight=w_tr)
best_r = grid_r.best_estimator_
print(f"\nRidge: alpha={grid_r.best_params_['ridge__alpha']:.3f}; CV RMSE={-grid_r.best_score_:.4f}")
RES["Ridge"] = metrics(y_te, best_r.predict(X_te), w_te, "test_")
print("тест: " + fmt(RES["Ridge"]))
print(f"max|pred_ridge - pred_wls| = {np.abs(best_r.predict(X_te) - pred_wls).max():.2e}")

rng = np.random.default_rng(42)
idx = rng.choice(len(X_tr), size=min(30000, len(X_tr)), replace=False)
grid_l = GridSearchCV(
    make_pipeline(StandardScaler(), Lasso(random_state=42, max_iter=3000, tol=1e-3,
                                          selection="random")),
    {"lasso__alpha": np.logspace(-6, -3, 7)}, cv=GroupKFold(n_splits=3),
    scoring="neg_root_mean_squared_error", n_jobs=1)
grid_l.fit(X_tr.iloc[idx], y_tr[idx], groups=groups[idx], lasso__sample_weight=w_tr[idx])
alpha_l = grid_l.best_params_["lasso__alpha"]
best_l = make_pipeline(StandardScaler(), Lasso(alpha=alpha_l, random_state=42,
                                               max_iter=5000, tol=1e-4))
best_l.fit(X_tr, y_tr, lasso__sample_weight=w_tr)
print(f"\nLasso: alpha={alpha_l:.6f}; CV RMSE(подвыборка)={-grid_l.best_score_:.4f}")
RES["Lasso"] = metrics(y_te, best_l.predict(X_te), w_te, "test_")
print("тест: " + fmt(RES["Lasso"]))
print(f"ненулевых коэффициентов: {(np.abs(best_l.named_steps['lasso'].coef_) > 1e-8).sum()} "
      f"из {X_tr.shape[1] - 1}")

rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=15, max_features=0.35,
                           n_jobs=1, random_state=42)
rf.fit(X_tr, y_tr, sample_weight=w_tr)
pred_rf = rf.predict(X_te)
RES["RandomForest"] = metrics(y_te, pred_rf, w_te, "test_")
print("\nСлучайный лес, тест: " + fmt(RES["RandomForest"]))
RES["Baseline(mean)"] = metrics(y_te, np.full_like(y_te, wavg(y_tr, w_tr)), w_te, "test_")

cols = ["test_r2", "test_rmse", "test_mae", "test_r2_w", "test_rmse_w", "test_mae_w"]
comp = pd.DataFrame(RES).T[cols]
print("\nсравнение моделей (тест 2019):\n", comp.round(4).to_string())

comp.index = [MODEL_NAMES.get(i, i) for i in comp.index]
ord_ = comp.sort_values("test_r2").index
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
sns.barplot(x=comp.loc[ord_, "test_r2"], y=ord_, color="#1f4e79", ax=axes[0], errorbar=None)
axes[0].set_xlabel("R² на тестовой выборке")
axes[0].set_ylabel("")
axes[0].set_title("Коэффициент детерминации")
for i, v in enumerate(comp.loc[ord_, "test_r2"]):
    axes[0].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
sns.barplot(x=comp.loc[ord_, "test_rmse"], y=ord_, color="#2e7d5b", ax=axes[1], errorbar=None)
axes[1].set_xlabel("RMSE на тестовой выборке")
axes[1].set_ylabel("")
axes[1].set_title("Среднеквадратичная ошибка")
for i, v in enumerate(comp.loc[ord_, "test_rmse"]):
    axes[1].text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8.5)
for ax in axes:
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
fig.tight_layout()
save(fig, "fig13_model_comparison.png")

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
for ax, pred, title, cmap in [(axes[0], pred_wls, "Тест 2019: WLS", "Blues"),
                              (axes[1], pred_rf, "Тест 2019: случайный лес", "Greens")]:
    hb = ax.hexbin(y_te, pred, gridsize=45, cmap=cmap, mincnt=1)
    ax.plot([0, 1], [0, 1], "r--", lw=1.2)
    ax.set_xlabel("Фактическая доля")
    ax.set_ylabel("Предсказанная доля")
    ax.set_title(title)
    fig.colorbar(hb, ax=ax, label="ячеек")
fig.tight_layout()
save(fig, "fig14_pred_vs_actual.png")

fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.4))
axes[0, 0].scatter(pred_tr, resid, s=3, alpha=0.25, color="#1f4e79")
axes[0, 0].axhline(0, color="r", lw=1)
axes[0, 0].set_xlabel("Предсказанная доля")
axes[0, 0].set_ylabel("Остаток")
axes[0, 0].set_title("Остатки vs предсказания")
sns.histplot(resid, bins=60, color="#1f4e79", ax=axes[0, 1])
axes[0, 1].set_xlabel("Остаток")
axes[0, 1].set_title("Распределение остатков")
sm.qqplot(resid[::20], line="45", ax=axes[1, 0], markerfacecolor="#1f4e79",
          markersize=2, alpha=0.4)
axes[1, 0].set_title("Q-Q график остатков")
sns.scatterplot(x=np.log10(tr.n_files), y=resid, s=3, alpha=0.25, color="#1f4e79",
                ax=axes[1, 1])
axes[1, 1].axhline(0, color="r", lw=1)
axes[1, 1].set_xlabel("log10(размер ячейки)")
axes[1, 1].set_ylabel("Остаток")
axes[1, 1].set_title("Остатки vs размер ячейки")
fig.tight_layout()
save(fig, "fig15_residuals.png")

coef = pd.DataFrame({"coef": wls.params, "p": wls.pvalues})
age_coef = {lvl: coef.loc[f"C(age)[T.{lvl}]", "coef"] for lvl in AGE_ORDER[1:]}
age_coef["16-21"] = 0.0
edu_coef = {lvl: coef.loc[f"C(education)[T.{lvl}]", "coef"] for lvl in EDU_ORDER[1:]}
edu_coef["1"] = 0.0
print("\nкоэффициенты МНК (п.п. доли трудоустройства):")
print("возраст (база 16-21): " + ", ".join(f"{k}: {v * 100:+.2f}" for k, v in age_coef.items()))
print("образование (база начальное): " + ", ".join(f"{k}: {v * 100:+.2f}" for k, v in edu_coef.items()))
mon_coef = {k: v for k, v in coef.coef.items() if k.startswith("C(month)[T.")}
print("месяц (база январь): " + ", ".join(
    f"{k.split('[T.')[-1].rstrip(']')}: {v * 100:+.2f}" for k, v in mon_coef.items()))
print("непрерывные: " + ", ".join(
    f"{k}: {coef.loc[k, 'coef'] * 100:+.2f} (p={coef.loc[k, 'p']:.2g})"
    for k in ["share_rep", "share_dnw", "log_n"]))

fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
sns.barplot(x=AGE_ORDER, y=[age_coef[k] * 100 for k in AGE_ORDER], color="#1f4e79",
            ax=axes[0], errorbar=None)
axes[0].axhline(0, color="k", lw=0.8)
axes[0].set_xlabel("Возрастная группа")
axes[0].set_ylabel("Отклонение от базы, п.п.")
axes[0].set_title("Эффект возраста (база 16–21)")
plt.setp(axes[0].get_xticklabels(), rotation=30)
sns.barplot(x=EDU_LABELS, y=[edu_coef[k] * 100 for k in EDU_ORDER], color="#2e7d5b",
            ax=axes[1], errorbar=None)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_ylabel("Отклонение от базы, п.п.")
axes[1].set_title("Эффект образования (база — начальное)")
plt.setp(axes[1].get_xticklabels(), rotation=25)
fig.tight_layout()
save(fig, "fig16_coefficients.png")

reg_coef = wls.params[[i for i in wls.params.index if i.startswith("C(region)[T.")]]
print(f"региональные эффекты: min={reg_coef.min() * 100:.1f} п.п.; "
      f"max={reg_coef.max() * 100:.1f} п.п.; sd={reg_coef.std() * 100:.1f} п.п.")

print("\nвнешняя проверка на 2020 г.")
cells = pd.read_pickle(CELLS)
e20 = cells[(cells.year == 2020) & (cells.n_files >= 5) & (cells.month <= 9)].copy()
e20["gender"] = e20["gender"].replace("NA", np.nan)
e20 = e20.dropna(subset=["gender"])
e20["education"] = e20["education"].fillna("NA")
e20["age"] = pd.Categorical(e20["age"].astype(str), c["age"].cat.categories, ordered=True)
e20["education"] = pd.Categorical(e20["education"], c["education"].cat.categories)
e20["gender"] = pd.Categorical(e20["gender"].astype(int))
e20["month"] = pd.Categorical(e20["month"])
e20["year"] = pd.Categorical(e20["year"])
e20["year_num"] = 2020.0
e20["region"] = pd.Categorical(e20.region)
e20["log_n"] = np.log10(e20.n_files)
print(f"2020 (янв-сен, n_files>=5): {len(e20):,} ячеек; {int(e20.n_files.sum()):,} дел")

X_20 = patsy.build_design_matrices([X_tr.design_info], e20, return_type="dataframe")[0]
for name, d, X_ in [("2019 (тест)", te, X_te), ("2020 (янв-сен)", e20, X_20)]:
    pred = wls.predict(X_)
    y = d.share_emp.to_numpy()
    w = d.n_files.to_numpy()
    mm = metrics(y, pred, w)
    print(f"{name}: n={len(d):,}; R2={mm['r2_w']:.4f}; MAE={mm['mae']:.4f}; "
          f"MAE_w={mm['mae_w']:.4f}; факт={wavg(y, w):.4f}; прогноз={wavg(pred, w):.4f}; "
          f"смещение={wavg(pred - y, w):+.4f}")


def monthly(d, X_):
    t = d.assign(pred=wls.predict(X_)).groupby("month", observed=True).apply(
        lambda g: pd.Series({"fact": wavg(g.share_emp, g.n_files),
                             "pred": wavg(g.pred, g.n_files)}), include_groups=False)
    return t


m19 = monthly(te, X_te)
m20 = monthly(e20, X_20)
m19.index = [f"2019-{int(i):02d}" for i in m19.index]
m20.index = [f"2020-{int(i):02d}" for i in m20.index]
mm = pd.concat([m19, m20])
fig, ax = plt.subplots(figsize=(9.0, 4.0))
x = np.arange(len(mm))
ax.plot(x, mm.fact, "o-", color="#1f4e79", lw=1.8, ms=4, label="Факт")
ax.plot(x, mm.pred, "s--", color="#cb181d", lw=1.5, ms=4, label="Прогноз модели")
ax.axvline(len(m19) - 0.5, color="gray", ls=":", lw=1)
ax.text(len(m19) + 0.2, 0.06, "2020 г.", color="gray", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(mm.index, rotation=90, fontsize=7.5)
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_ylabel("Доля трудоустроенных")
ax.set_title("Внешняя проверка: факт и прогноз по месяцам")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
save(fig, "fig17_external_2020.png")

print("\nпроверки устойчивости")
cats = EDU_ORDER


def edu_coefs(res):
    out = {lvl: res.params[f"C(education)[T.{lvl}]"] for lvl in cats
           if f"C(education)[T.{lvl}]" in res.params.index}
    out[cats[0]] = 0.0
    return out


res_main, m_main = fit_eval(tr, te)
print(f"основная модель: R2={res_main.rsquared:.4f}; тест: {fmt(m_main)}")
edu_main = edu_coefs(res_main)

cells19 = cells[cells.year <= 2019]
na_share = (cells19.assign(x=cells19.n_files.where(cells19.education == "NA", 0))
            .groupby("region", observed=True)
            .apply(lambda g: g.x.sum() / g.n_files.sum(), include_groups=False))
keep_regions = na_share[na_share < 0.5].index
res_edu, m_edu = fit_eval(tr[tr.region.isin(keep_regions)], te[te.region.isin(keep_regions)])
edu_sub = edu_coefs(res_edu)
print(f"подвыборка с образованием: регионов={len(keep_regions)}; R2={res_edu.rsquared:.4f}; "
      f"тест: {fmt(m_edu)}")
print("эффекты образования (п.п., база — начальное):")
for lvl in cats[1:]:
    print(f"  {lvl:>3s} все={edu_main[lvl] * 100:+11.1f} без_NA_регионов={edu_sub.get(lvl, np.nan) * 100:+11.1f}")

res_logit, m_logit = fit_eval(tr, te, target="logit_share")
print(f"логит-модель: R2={res_logit.rsquared:.4f}; тест: {fmt(m_logit)}")
res_ols, m_ols = fit_eval(tr, te, weighted=False)
print(f"невзвешенный МНК: R2={res_ols.rsquared:.4f}; тест: {fmt(m_ols)}")
res_nolog, m_nolog = fit_eval(tr, te, formula=FORMULA.replace(" + log_n", ""))
print(f"без log_n: R2={res_nolog.rsquared:.4f}; тест: {fmt(m_nolog)}")
for v in ["share_rep", "share_dnw"]:
    print(f"{v}: main={res_main.params[v] * 100:+.1f}; ols={res_ols.params[v] * 100:+.1f}; "
          f"logit={res_logit.params[v] * 100:+.2f}")

rows = []
for lvl, lab in zip(cats, EDU_LABELS):
    rows.append({"Спецификация": "Все регионы", "Образование": lab, "Эффект": edu_main[lvl] * 100})
    rows.append({"Спецификация": "Регионы с данными", "Образование": lab,
                 "Эффект": edu_sub.get(lvl, np.nan) * 100})
fig, ax = plt.subplots(figsize=(9.0, 3.9))
sns.barplot(data=pd.DataFrame(rows), x="Образование", y="Эффект", hue="Спецификация",
            ax=ax, errorbar=None, palette=["#9ecae1", "#1f4e79"])
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("Отклонение от базы, п.п.")
ax.set_xlabel("")
ax.set_title("Эффект образования: все регионы vs регионы с данными")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
save(fig, "fig18_education_robust.png")

print("\nкалибровка и структура ошибок")
te = te.assign(pred=pred_wls, err=y_te - pred_wls)
te["decile"] = pd.qcut(te.pred, 10, labels=False, duplicates="drop")
cal = te.groupby("decile").apply(
    lambda g: pd.Series({"pred": wavg(g.pred, g.n_files), "fact": wavg(g.share_emp, g.n_files),
                         "n": len(g)}), include_groups=False)
print("калибровка по децилям:\n", cal.round(3).to_string())
fig, ax = plt.subplots(figsize=(5.6, 4.4))
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Идеальная калибровка")
ax.plot(cal.pred, cal.fact, "o-", color="#1f4e79", lw=1.8, ms=6, label="Факт по децилям")
ax.set_xlabel("Средний прогноз в дециле")
ax.set_ylabel("Средняя фактическая доля")
ax.set_title("Калибровка модели (тест 2019)")
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.legend(frameon=False, loc="upper left")
ax.set_xlim(0.2, 0.85)
ax.set_ylim(0.2, 0.85)
fig.tight_layout()
save(fig, "fig19_calibration.png")

reg = te.groupby("region", observed=True).apply(
    lambda g: pd.Series({"mae_w": wavg(np.abs(g.err), g.n_files), "bias": wavg(g.err, g.n_files),
                         "n": g.n_files.sum()}), include_groups=False)
reg = reg.sort_values("mae_w", ascending=False)
print("топ-10 регионов по взвеш. MAE:\n", reg.head(10).round(3).to_string())
fig, ax = plt.subplots(figsize=(8.0, 4.0))
sns.barplot(x=reg.head(10).mae_w.values,
            y=reg.head(10).index.str.replace(" область", " обл.", regex=False).str.replace(
                "Республика ", "Респ. ", regex=False),
            color="#cb181d", ax=ax, errorbar=None)
ax.set_xlabel("Взвешенный MAE на тесте")
ax.set_ylabel("")
ax.set_title("Наибольшие ошибки модели по регионам (2019)")
fig.tight_layout()
save(fig, "fig20_errors_by_region.png")
print(f"средний взвеш. MAE по регионам: {wavg(reg.mae_w, reg.n):.4f}; "
      f"разброс: {reg.mae_w.min():.3f} … {reg.mae_w.max():.3f}")
te["size_bin"] = pd.cut(te.n_files, [5, 10, 20, 50, 100, 1000, 20000], include_lowest=True)
print("ошибки по размеру ячейки:\n", te.groupby("size_bin", observed=True).apply(
    lambda g: pd.Series({"mae_w": wavg(np.abs(g.err), g.n_files), "bias": wavg(g.err, g.n_files),
                         "cells": len(g)}), include_groups=False).round(3).to_string())

print("\nрезервы улучшения")
improve = {}
improve["base"] = m_main


def fit_log(formula, name, beta=False):
    res, m = fit_eval(tr, te, formula=formula, beta=beta)
    improve[name] = m
    print(f"{name:38s} R2w={m['r2_w']:.4f}  RMSEw={m['rmse_w']:.4f}  k={X_tr.shape[1]}")
    return m


fit_log(FORMULA + " + C(region):year_num", "+ региональные тренды")
fit_log(FORMULA + " + C(month):year_num", "+ сезонность во времени")
fit_log(FORMULA + " + C(age):C(education)", "+ возраст × образование")
fit_log(FORMULA + " + C(region):year_num + C(age):C(education)", "+ тренды и взаимодействия")
fit_log(FORMULA, "дробная логит-модель", beta=True)

p = te.share_emp.clip(0.001, 0.999).to_numpy()
n = te.n_files.to_numpy()
noise = p * (1 - p) / n
y = te.share_emp.to_numpy()
w = n / n.sum()
var_y = np.average((y - wavg(y, w)) ** 2, weights=w)
noise_w = np.average(noise, weights=w)
ceiling = 1 - noise_w / var_y
var_y_u = np.var(y, ddof=1)
noise_u = float(np.mean(noise))
print(f"потолок R2 (тест 2019): дисперсия={var_y:.5f}; шум ячейки={noise_w:.5f}; "
      f"потолок={ceiling:.4f}; базовая={improve['base']['r2_w']:.4f} "
      f"({improve['base']['r2_w'] / ceiling:.1%} от потолка)")
print(f"без весов: var={var_y_u:.5f}; шум={noise_u:.5f}; потолок={1 - noise_u / var_y_u:.4f}")

names = {"base": "Базовая (МНК)", "season_trend": "+ сезонность во времени",
         "age_edu": "+ возраст × образование", "region_trend": "+ региональные тренды",
         "all": "+ тренды и взаимодействия", "beta": "Дробная логит-модель"}
df = pd.DataFrame([{"Спецификация": names.get(k, k), "R2": v["r2_w"]} for k, v in improve.items()]
                  + [{"Спецификация": "Случайный лес (глава 5)",
                      "R2": RES["RandomForest"]["test_r2_w"]},
                     {"Спецификация": "Потолок (взвеш.)", "R2": ceiling}]).sort_values("R2")
fig, ax = plt.subplots(figsize=(8.2, 4.2))
colors = ["#9ecae1"] * len(df)
colors[-1] = "#cb181d"
sns.barplot(data=df, y="Спецификация", x="R2", palette=colors, ax=ax, errorbar=None)
for i, v in enumerate(df.R2):
    ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=8.5)
ax.set_xlim(0, 0.92)
ax.set_xlabel("R² на тестовой выборке 2019 (взвеш.)")
ax.set_ylabel("")
ax.set_title("Резервы улучшения модели и теоретический потолок")
fig.tight_layout()
save(fig, "fig21_improvement.png")
print("\n" + df.to_string(index=False))
