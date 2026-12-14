import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import patsy
import statsmodels.formula.api as smf
from matplotlib.ticker import PercentFormatter
from _common import AGE_ORDER, EDU_NAMES, EDU_ORDER, FORMULA, MONTHS, save, wagg

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.titleweight"] = "semibold"

CELLS = r"analysis/cells.pkl"
HIST = r"analysis/count_hist.npy"
PARQUET = r"analysis/modeling.parquet"

YEAR_COLORS = {2017: "#a6cee3", 2018: "#1f78b4", 2019: "#08306b", 2020: "#cb181d"}


cells = pd.read_pickle(CELLS)
cells["month_name"] = cells["month"].map(dict(zip(range(1, 13), MONTHS)))
print(f"ячеек={len(cells):,}; дел={int(cells.n_files.sum()):,}")

hist = np.load(HIST)
vals = np.nonzero(hist[:2000])[0]
cum = np.cumsum(hist) / hist.sum()
mx = np.nonzero(hist)[0].max()
tot = int(hist.sum())
print(f"count: max={mx}; среднее={(np.arange(len(hist)) * hist).sum() / tot:.2f}")
print(f"P(=1)={cum[1]:.4f}; P(<=2)={cum[2]:.4f}; P(<=5)={cum[5]:.4f}; "
      f"P(<=10)={cum[10]:.4f}; P(>100)={1 - cum[100]:.4f}; P(>1000)={1 - cum[1000]:.4f}")

fig, ax = plt.subplots(figsize=(6.4, 3.9))
sns.scatterplot(x=vals, y=hist[vals], s=10, color="#1f4e79", ax=ax, legend=False)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Число личных дел в наблюдении (count)")
ax.set_ylabel("Частота (лог. шкала)")
ax.set_title("Распределение размера наблюдения")
save(fig, "fig01_count_dist.png")

m = cells.groupby(["year", "month"], observed=True).agg(
    n_files=("n_files", "sum"), n_emp=("n_emp", "sum")).reset_index()
m["share"] = m.n_emp / m.n_files
m["date"] = pd.to_datetime(dict(year=m.year, month=m.month, day=1))

fig, ax = plt.subplots(figsize=(7.2, 3.7))
sns.lineplot(data=m, x="date", y=m.n_files / 1000, color="#1f4e79", lw=1.9, ax=ax)
ax.axvspan(pd.Timestamp("2020-01-01"), m.date.max(), color="#cb181d", alpha=0.07)
ax.text(pd.Timestamp("2020-02-15"), m.n_files.max() / 1000 * 0.72, "2020 г.",
        color="#cb181d", fontsize=9, fontweight="semibold")
ax.set_xlabel("")
ax.set_ylabel("Личных дел, тыс.")
ax.set_title("Число обращений в ЦЗН по месяцам, 2017–2020")
save(fig, "fig02_monthly_volume.png")

fig, ax = plt.subplots(figsize=(7.2, 3.7))
sns.lineplot(data=m, x="date", y="share", color="#1f4e79", lw=1.9, ax=ax)
ax.axvspan(pd.Timestamp("2020-01-01"), m.date.max(), color="#cb181d", alpha=0.07)
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xlabel("")
ax.set_ylabel("Доля трудоустроенных")
ax.set_title("Доля трудоустроенных по месяцам, 2017–2020")
save(fig, "fig03_monthly_share.png")
print(f"пик: {m.loc[m.n_files.idxmax(), 'date']:%Y-%m} = {m.n_files.max():,} дел; "
      f"доля 2020 в объёме: {m.loc[m.year == 2020, 'n_files'].sum() / m.n_files.sum():.3f}")

by_age = wagg(cells, ["age", "year"]).reset_index()
by_age["age"] = pd.Categorical(by_age["age"], AGE_ORDER, ordered=True)
fig, ax = plt.subplots(figsize=(7.6, 4.2))
sns.lineplot(data=by_age, x="age", y="share", hue="year", marker="o", ms=5,
             palette=YEAR_COLORS, lw=1.7, ax=ax)
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xlabel("Возрастная группа")
ax.set_ylabel("Доля трудоустроенных")
ax.set_title("Доля трудоустройства по возрасту и годам")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, title="Год")
save(fig, "fig04_age.png")

by_edu = wagg(cells, ["education", "year"]).reset_index()
by_edu["edu_label"] = pd.Categorical(by_edu.education.map(EDU_NAMES),
                                     [EDU_NAMES[k] for k in EDU_ORDER], ordered=True)
fig, ax = plt.subplots(figsize=(8.4, 4.2))
sns.barplot(data=by_edu, x="edu_label", y="share", hue="year",
            palette=YEAR_COLORS, errorbar=None, ax=ax)
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xlabel("")
ax.set_ylabel("Доля трудоустроенных")
ax.set_title("Доля трудоустройства по уровню образования и годам")
plt.setp(ax.get_xticklabels(), rotation=15)
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, title="Год")
save(fig, "fig05_education.png")

by_d = wagg(cells[cells.year <= 2019], "district").reset_index().sort_values("share")
by_d["label"] = by_d.district.str.replace(" федеральный округ", "", regex=False)
fig, ax = plt.subplots(figsize=(7.6, 3.9))
sns.barplot(data=by_d, y="label", x="share", color="#1f4e79", ax=ax, errorbar=None)
for i, v in enumerate(by_d.share):
    ax.text(v + 0.006, i, f"{v:.1%}", va="center", fontsize=8.5)
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xlabel("Доля трудоустроенных, 2017–2019")
ax.set_ylabel("")
ax.set_xlim(0, by_d.share.max() * 1.15)
ax.set_title("Доля трудоустройства по федеральным округам, 2017–2019")
save(fig, "fig06_district.png")

mat = wagg(cells[cells.year != 2020], ["region", "year"]).reset_index().pivot(
    index="region", columns="year", values="share")
mat = mat.loc[mat.mean(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(5.4, 11.5))
sns.heatmap(mat, cmap="RdYlGn", vmin=0.05, vmax=0.75, ax=ax,
            cbar_kws={"format": PercentFormatter(1.0, decimals=0), "shrink": 0.5},
            xticklabels=True, yticklabels=True)
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=6)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_title("Доля трудоустройства по регионам (2017–2019)")
save(fig, "fig07_region_heatmap.png")
print(f"регион-лидер: {mat.index[0]} ({mat.iloc[0].mean():.3f}); "
      f"аутсайдер: {mat.index[-1]} ({mat.iloc[-1].mean():.3f})")

s = wagg(cells[cells.year <= 2019], "month").reset_index()
s["mname"] = s.month.map(dict(zip(range(1, 13), MONTHS)))
fig, ax = plt.subplots(figsize=(7.0, 3.4))
sns.barplot(data=s, x="mname", y="share", color="#1f4e79", ax=ax, errorbar=None)
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_xlabel("")
ax.set_ylabel("Доля трудоустроенных")
ax.set_title("Сезонность доли трудоустройства, 2017–2019")
save(fig, "fig08_seasonality.png")
print("сезонность, доля по месяцам (%):\n", (s.share * 100).round(1).to_string())

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
ax = axes[0]
sns.histplot(cells.share_emp, bins=40, color="#1f4e79", ax=ax)
ax.set_xlabel("Доля трудоустроенных в ячейке")
ax.set_ylabel("Число ячеек")
ax.set_title("Распределение целевой переменной")
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
ax = axes[1]
grp = (cells.groupby(pd.qcut(np.log10(cells.n_files), 12, duplicates="drop"),
                     observed=True)
       .agg(x=("n_files", "median"), y=("n_emp", "sum"), n=("n_files", "sum")))
grp["share"] = grp.y / grp.n
sns.lineplot(data=grp, x="x", y="share", marker="o", color="#1f4e79", ax=ax)
ax.set_xscale("log")
ax.set_xlabel("Размер ячейки (медиана, лог. шкала)")
ax.set_ylabel("Взвешенная доля трудоустроенных")
ax.set_title("Доля трудоустройства и размер ячейки")
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
fig.tight_layout()
save(fig, "fig09_target.png")
print(f"share_emp: среднее={cells.share_emp.mean():.3f}; медиана={cells.share_emp.median():.3f}; "
      f"взвеш.={cells.n_emp.sum() / cells.n_files.sum():.3f}")

num = pd.DataFrame({
    "Трудоустройство": cells.share_emp,
    "Повторные": cells.share_rep,
    "Без опыта": cells.share_dnw,
    "log(размер)": np.log10(cells.n_files),
    "Возраст (код)": pd.Categorical(cells.age, AGE_ORDER).codes,
    "Образование (код)": pd.Categorical(cells.education, EDU_ORDER).codes,
    "Месяц": cells.month,
    "Год": cells.year,
})
corr = num.corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.8, 5.4))
sns.heatmap(corr, cmap="RdBu_r", vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"size": 7.5}, ax=ax, cbar_kws={"shrink": 0.75})
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)
ax.set_title("Корреляции Спирмена (ячейки)")
save(fig, "fig10_corr.png")
print("корреляции с целевой:\n", corr["Трудоустройство"].round(3).to_string())

sub = cells[cells.year <= 2019].copy()
g = sub.groupby("year", observed=True).apply(
    lambda d: pd.Series({"all": d.n_files.sum(),
                         "na": d.loc[d.education == "NA", "n_files"].sum()}),
    include_groups=False)
g["na_share"] = g.na / g["all"]
print("\nдоля 'не указано' по образованию (взвеш.):\n", g.to_string())
print("\nпол (2017-2019):\n", wagg(sub, "gender").to_string())
sub["rep"] = np.where(sub.share_rep == 1, "все повторные",
                      np.where(sub.share_rep == 0, "все первичные", "смешанные"))
sub["dnw"] = np.where(sub.share_dnw == 1, "все без опыта",
                      np.where(sub.share_dnw == 0, "все с опытом", "смешанные"))
print("\nповторное обращение:\n", wagg(sub, "rep").to_string())
print("\nранее не работал:\n", wagg(sub, "dnw").to_string())
print("\nn_files:\n", cells.n_files.describe().to_string())
print(f"ячеек n_files<10: {(cells.n_files < 10).mean():.3f}; <5: {(cells.n_files < 5).mean():.3f}")
print("\nмедианный размер по годам:\n",
      cells.groupby("year", observed=True).n_files.median().to_string())
print("\nобъём по годам:\n", cells.groupby("year", observed=True).n_files.sum().to_string())
print(f"\nпокрытие регион-месяц: {cells.groupby(['region', 'month_application'], observed=True).ngroups} "
      f"из {cells.region.nunique() * 48}")
r = wagg(cells, "region").sort_values("share", ascending=False)
print("\nтоп-5 регионов:\n", r.head(5).to_string())
print("худшие 5:\n", r.tail(5).to_string())
print(f"\nразброс по регионам: min={r.share.min():.3f}; max={r.share.max():.3f}; "
      f"std={r.share.std():.3f}")

c = cells[cells.year <= 2019].copy()
c = c[c.n_files >= 5].copy()
print(f"\nпроверка округов: ячеек={len(c):,}; дел={int(c.n_files.sum()):,}")
w = c.n_files.to_numpy(dtype=float)
y = c.share_emp.to_numpy(dtype=float)
W = w.sum()
ybar = (w * y).sum() / W
dist_mean = c.groupby("district", observed=True).apply(
    lambda g: (g.n_files * g.share_emp).sum() / g.n_files.sum(), include_groups=False)
reg_mean = c.groupby("region", observed=True).apply(
    lambda g: (g.n_files * g.share_emp).sum() / g.n_files.sum(), include_groups=False)
reg_dist = c.groupby("region", observed=True).district.first()
SS_tot = float((w * (y - ybar) ** 2).sum())
SS_dist = float((c.groupby("district", observed=True).n_files.sum() * (dist_mean - ybar) ** 2).sum())
SS_reg = float((c.groupby("region", observed=True).n_files.sum()
                * (reg_mean - reg_dist.map(dist_mean).reindex(reg_mean.index)) ** 2).sum())
SS_within = float((w * (y - c.region.map(reg_mean).to_numpy()) ** 2).sum())
print("разложение взвешенной дисперсии:\n"
      f"  между округами={SS_dist / SS_tot:.1%}; "
      f"между регионами в округе={SS_reg / SS_tot:.1%}; "
      f"внутри региона={SS_within / SS_tot:.1%}; "
      f"итого территорией={(SS_dist + SS_reg) / SS_tot:.1%}")

c["age"] = pd.Categorical(c["age"], AGE_ORDER, ordered=True)
c["edu"] = pd.Categorical(c["education"], EDU_ORDER)
c["month_c"] = pd.Categorical(c["month"].astype(str))
c["gender_c"] = pd.Categorical(c["gender"].astype(str))
base = "share_emp ~ C(age) + C(edu) + C(gender_c) + C(month_c)"
m_dist = smf.wls(base + " + C(district)", data=c, weights=c.n_files).fit()
m_reg = smf.wls(base + " + C(region)", data=c, weights=c.n_files).fit()
for name, mm in [("округа", m_dist), ("регионы", m_reg)]:
    print(f"{name}: R2={mm.rsquared:.4f}; R2_adj={mm.rsquared_adj:.4f}; "
          f"AIC={mm.aic:,.0f}; BIC={mm.bic:,.0f}; k={int(mm.df_model) + 1}")
f_test = m_reg.compare_f_test(m_dist)
print(f"F-тест округа→регионы: F={f_test[0]:.1f}; p={f_test[1]:.3g}; прирост R2="
      f"{m_reg.rsquared - m_dist.rsquared:.4f}")
print(f"R2 только округов={1 - (w * (y - c.district.map(dist_mean).to_numpy()) ** 2).sum() / SS_tot:.4f}; "
      f"только регионов={1 - (w * (y - c.region.map(reg_mean).to_numpy()) ** 2).sum() / SS_tot:.4f}")
tab = pd.DataFrame({"share": reg_mean, "district": reg_dist})
stat = tab.groupby("district", observed=True).share.agg(["min", "median", "max", "count"])
stat["range"] = stat["max"] - stat["min"]
stat = stat.sort_values("median")
print("разброс региональных долей внутри округов:\n", stat.round(3).to_string())

fig, ax = plt.subplots(figsize=(9.4, 4.4))
sns.boxplot(data=tab, x="district", y="share", order=stat.index[::-1], width=0.55,
            color="#c9d9e8", fliersize=0, ax=ax)
sns.stripplot(data=tab, x="district", y="share", order=stat.index[::-1], size=4,
              color="#1f4e79", alpha=0.8, ax=ax)
ax.set_xticks(range(len(stat)))
ax.set_xticklabels([k.replace(" федеральный округ", "") for k in stat.index[::-1]],
                   rotation=25, ha="right")
ax.set_xlabel("")
ax.set_ylabel("Доля трудоустроенных (регион, 2017–2019)")
ax.set_title("Разброс региональных долей внутри федеральных округов")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
fig.tight_layout()
save(fig, "fig11_region_vs_district.png")

d = pd.read_parquet(PARQUET)
d["year_num"] = d["year"].astype(int).astype(float)
tr = d[d.period == "train"].copy()
Xd = patsy.dmatrices(FORMULA, tr, return_type="dataframe")
X = Xd[1]
Xv = X.loc[:, X.std() > 0]
vif = pd.Series(np.diag(np.linalg.inv(np.corrcoef(Xv.to_numpy(), rowvar=False))),
                index=Xv.columns).sort_values(ascending=False)
print(f"\nдизайн-матрица: {X.shape[1]} столбцов; VIF>10: {(vif > 10).sum()}; >5: {(vif > 5).sum()}")
print("топ-10 VIF:\n", vif.head(10).round(2).to_string())
groups = {}
for col in vif.index:
    for pref, g in [("C(region)", "регион"), ("C(age)", "возраст"),
                    ("C(education)", "образование"), ("C(gender)", "пол"),
                    ("C(month)", "месяц"), ("C(year)", "год")]:
        if col.startswith(pref):
            groups.setdefault(g, []).append(vif[col])
            break
    else:
        groups.setdefault("непрерывные", []).append(vif[col])
for g, v in groups.items():
    print(f"  VIF {g}: max={max(v):6.2f}; mean={np.mean(v):5.2f}")
Z = (Xv - Xv.mean()) / Xv.std()
sv = np.linalg.svd(Z.to_numpy(), compute_uv=False)
print(f"число обусловленности: {sv[0] / sv[-1]:,.0f}")
print(f"асимметрия share_emp={d.share_emp.skew():.3f}; logit={d.logit_share.skew():.3f}; "
      f"эксцесс share_emp={d.share_emp.kurt():.3f}; logit={d.logit_share.kurt():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
sns.histplot(d.share_emp, bins=40, color="#1f4e79", ax=axes[0])
axes[0].set_xlabel("Доля трудоустроенных")
axes[0].set_ylabel("Число ячеек")
axes[0].set_title("Целевая переменная после фильтра")
axes[0].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
sns.histplot(d.logit_share, bins=40, color="#2e7d5b", ax=axes[1])
axes[1].set_xlabel("logit(доля трудоустроенных)")
axes[1].set_ylabel("Число ячеек")
axes[1].set_title("Логит-преобразование целевой переменной")
fig.tight_layout()
save(fig, "fig12_target_logit.png")
