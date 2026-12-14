# ПРИЛОЖЕНИЕ А. СТРУКТУРА ПРОЕКТА И КЛЮЧЕВЫЕ ФРАГМЕНТЫ КОДА

```
kursovaya/
  dataset/            исходные данные (data.csv ~1 ГБ, meta.csv, справочник полей)
  analysis/           конвейер обработки
    _common.py        общие константы и помощники
    prepare.py        потоковая подготовка данных
    eda.py            разведочный анализ, рисунки 1-12
    model.py          моделирование, рисунки 13-21
  report/             главы отчёта (*.md) и рисунки (figures/)
  tools/build_report.py   сборка .docx
  requirements.txt    зафиксированные версии зависимостей
```

Формулу модели и общие константы мы задали в `_common.py`:

```python
FORMULA = ("share_emp ~ C(region) + C(age) + C(education) + C(gender) + C(month) "
           "+ year_num + share_rep + share_dnw + log_n")
```

В ячейки данные собирает `prepare.py`: он читает файл порциями и суммирует счётчики внутри группы.

```python
for i, chunk in enumerate(pd.read_csv(SRC, sep=";", usecols=COLS, dtype=DTYPES,
                                      encoding="utf-8", na_values=[""],
                                      keep_default_na=True, chunksize=1_000_000)):
    chunk["education"] = chunk["education"].fillna("NA")
    w = chunk["count"].astype("int64")
    chunk["n_files"] = w
    chunk["n_emp"] = w * (chunk["find_new_job"] == "True").astype("int8")
    g = chunk.groupby(KEYS, observed=True, sort=False)[
        ["n_files", "n_emp", "n_rep", "n_dnw"]].sum()
    parts.append(g)
```

Модель и метрики считает `model.py`:

```python
wls = sm.WLS(y_tr, X_tr, weights=w_tr).fit()
pred_wls = wls.predict(X_te)
RES["WLS"] = metrics(y_te, pred_wls, w_te, "test_")
```

Теоретический потолок мы выводим из биномиального шума ячейки:

```python
p = te.share_emp.clip(0.001, 0.999).to_numpy()
noise = p * (1 - p) / te.n_files.to_numpy()
var_y = np.average((y - wavg(y, w)) ** 2, weights=w)
ceiling = 1 - np.average(noise, weights=w) / var_y
```

Главные числа мы свели в таблицу. Из 252 989 ячеек после агрегирования в модель вошли 144 080: остальные не прошли фильтр по размеру. Внешняя проверка на 2020 г. дала R² = −8,97, то есть модель на этом периоде неприменима.

| Показатель | Значение |
|---|---|
| Наблюдений в исходном наборе | 4 347 416 |
| Личных дел | 10 190 214 |
| Ячеек после агрегирования | 252 989 |
| Ячеек в модели | 144 080 |
| Обучающая / тестовая выборки | 95 499 / 48 581 |
| R² (взвеш.) на тесте, МНК | 0,490 |
| R² (взвеш.) на тесте, случайный лес | 0,565 |
| Теоретический потолок R² | 0,825 |
| Доля от потолка (МНК) | 59,4 % |
| Территориальная доля дисперсии | 53,9 % |
| Внешняя проверка на 2020 г. | R² = −8,97 (неприменимо) |
