import numpy as np
import pandas as pd

from _common import wagg

SRC = r"dataset/data.csv"
CELLS = r"analysis/cells.pkl"
PARQUET = r"analysis/modeling.parquet"
HIST = r"analysis/count_hist.npy"

KEYS = ["region", "month_application", "age", "gender", "education"]
COLS = ["id"] + KEYS + ["district", "hc_repeat", "hc_didnotwork", "find_new_job", "count"]
DTYPES = {
    "id": "int64",
    "region": "category",
    "month_application": "category",
    "age": "category",
    "gender": "string",
    "education": "string",
    "district": "category",
    "hc_repeat": "string",
    "hc_didnotwork": "string",
    "find_new_job": "string",
    "count": "int64",
}

parts, ids, count_hist, pairs, nulls = [], [], {}, set(), None
rows = 0

for i, chunk in enumerate(pd.read_csv(SRC, sep=";", usecols=COLS, dtype=DTYPES,
                                      encoding="utf-8", na_values=[""],
                                      keep_default_na=True, chunksize=1_000_000)):
    rows += len(chunk)
    s = chunk.isna().sum()
    nulls = s if nulls is None else nulls + s
    for k, v in chunk["count"].value_counts().items():
        count_hist[int(k)] = count_hist.get(int(k), 0) + int(v)
    ids.append(chunk["id"].to_numpy())
    pairs.update(zip(chunk["region"].astype(str), chunk["district"].astype(str)))

    chunk["education"] = chunk["education"].fillna("NA")
    chunk["gender"] = chunk["gender"].fillna("NA")
    w = chunk["count"].astype("int64")
    chunk["n_files"] = w
    chunk["n_emp"] = w * (chunk["find_new_job"] == "True").astype("int8")
    chunk["n_rep"] = w * (chunk["hc_repeat"] == "True").astype("int8")
    chunk["n_dnw"] = w * (chunk["hc_didnotwork"] == "True").astype("int8")
    g = chunk.groupby(KEYS, observed=True, sort=False)[
        ["n_files", "n_emp", "n_rep", "n_dnw"]].sum()
    parts.append(g)
    print(f"chunk {i}: строк={len(chunk):,}, ячеек={len(g):,}", flush=True)

uids = np.unique(np.concatenate(ids))
del ids
print(f"\nстрок={rows:,}; уникальных id={len(uids):,}; дубликатов={rows - len(uids):,}")
print("пропуски:", {k: int(v) for k, v in nulls.items() if v})

mx = max(count_hist)
hist = np.zeros(mx + 1, dtype=np.int64)
for k, v in count_hist.items():
    hist[k] = v
np.save(HIST, hist)
tot = int(hist.sum())
cum = np.cumsum(hist)
print(f"count: значений={len(count_hist)}, max={mx}, "
      f"среднее={(np.arange(len(hist)) * hist).sum() / tot:.2f}")
print(f"P(=1)={cum[1]/tot:.4f}; P(<=2)={cum[2]/tot:.4f}; P(<=5)={cum[5]/tot:.4f}; "
      f"P(<=10)={cum[10]/tot:.4f}; P(>100)={1-cum[100]/tot:.4f}; P(>1000)={1-cum[1000]/tot:.4f}")

cells = (pd.concat(parts)
         .groupby(level=list(range(len(KEYS))), observed=True, sort=False).sum()
         .reset_index())
del parts

dist = pd.DataFrame(sorted(pairs), columns=["region", "district"])
assert dist.region.is_unique, dist[dist.region.duplicated()]
cells = cells.merge(dist, on="region", how="left")
print(f"\nячеек={len(cells):,}; регионов={cells.region.nunique()}; "
      f"округов={cells.district.nunique()}; без округа={int(cells.district.isna().sum())}")

cells["share_emp"] = cells["n_emp"] / cells["n_files"]
cells["share_rep"] = cells["n_rep"] / cells["n_files"]
cells["share_dnw"] = cells["n_dnw"] / cells["n_files"]
cells["year"] = cells["month_application"].str.slice(0, 4).astype("int16")
cells["month"] = cells["month_application"].str.slice(5, 7).astype("int8")
cells.to_pickle(CELLS)
print("сохранено:", CELLS)


print(f"\nвсего дел={int(cells.n_files.sum()):,}; трудоустроено={int(cells.n_emp.sum()):,}; "
      f"доля={cells.n_emp.sum() / cells.n_files.sum():.4f}")
print("\nпо годам:\n", wagg(cells, "year").to_string())
print("\nпо округам:\n", wagg(cells, "district").sort_values("share", ascending=False).to_string())
print("\nпо возрасту:\n", wagg(cells, "age").to_string())
print("\nпо образованию:\n", wagg(cells, "education").to_string())

c = cells[cells.year <= 2019].copy()
c = c[c.n_files >= 5].copy()
print(f"\nфильтр 2017-2019, n_files>=5: ячеек={len(c):,}; дел={int(c.n_files.sum()):,} "
      f"({c.n_files.sum() / 10_190_214:.3f} от объёма)")

n_before = len(c)
c["gender"] = c["gender"].replace("NA", np.nan)
c = c.dropna(subset=["gender"])
print(f"удалено ячеек без пола: {n_before - len(c)}")

c["education"] = c["education"].fillna("NA")
c["age"] = c["age"].astype(str)
c["log_n"] = np.log10(c["n_files"])
c["share_emp_c"] = c["share_emp"].clip(1e-3, 1 - 1e-3)
c["logit_share"] = np.log(c.share_emp_c / (1 - c.share_emp_c))
c["period"] = np.where(c.year == 2019, "test", "train")

c = c[["region", "district", "year", "month", "age", "gender", "education",
       "n_files", "n_emp", "share_emp", "logit_share", "share_rep", "share_dnw",
       "log_n", "period"]].reset_index(drop=True)

c["region"] = c["region"].astype("category")
c["age"] = pd.Categorical(c["age"], ["16-21", "22-27", "28-33", "34-39",
                                     "40-45", "46-51", "52-57", "58-60"], ordered=True)
c["education"] = pd.Categorical(c["education"], ["1", "2", "3", "4", "6", "9", "NA"])
c["gender"] = pd.Categorical(c["gender"].astype(int))
c["month"] = pd.Categorical(c["month"])
c["year"] = pd.Categorical(c["year"])

assert c.isna().sum().sum() == 0, c.isna().sum()
assert (c.n_files >= 5).all()
assert c.share_emp.between(0, 1).all()
assert c.period.isin(["train", "test"]).all()

c.to_parquet(PARQUET, index=False)

print(f"\nнабор: {c.shape[0]:,} строк, {c.shape[1]} столбцов; "
      f"train={(c.period == 'train').sum():,}; test={(c.period == 'test').sum():,}")
print("\nshare_emp:\n", c.share_emp.describe().round(4).to_string())
print(f"share_emp=0: {(c.share_emp == 0).mean():.4f}; =1: {(c.share_emp == 1).mean():.4f}; "
      f"в [0.05; 0.95]: {c.share_emp.between(0.05, 0.95).mean():.4f}")
print("\nlogit_share:\n", c.logit_share.describe().round(3).to_string())
print("\nshare_rep / share_dnw / log_n:\n",
      c[["share_rep", "share_dnw", "log_n"]].describe().round(3).to_string())
print("\nсохранено:", PARQUET)
