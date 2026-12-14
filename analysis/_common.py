MONTHS = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн", "Июл", "Авг", "Сен", "Окт", "Ноя", "Дек"]
AGE_ORDER = ["16-21", "22-27", "28-33", "34-39", "40-45", "46-51", "52-57", "58-60"]
EDU_ORDER = ["1", "2", "3", "4", "6", "9", "NA"]
EDU_NAMES = {"1": "Начальное", "2": "Основное общее", "3": "Среднее общее",
             "4": "Среднепроф.", "6": "Высшее", "9": "Другое", "NA": "Не указано"}

FORMULA = ("share_emp ~ C(region) + C(age) + C(education) + C(gender) + C(month) "
           "+ year_num + share_rep + share_dnw + log_n")


def save(fig, name):
    import matplotlib.pyplot as plt
    fig.savefig(f"report/figures/{name}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def wagg(df, by):
    t = df.groupby(by, observed=True)[["n_files", "n_emp"]].sum()
    t["share"] = t.n_emp / t.n_files
    return t
