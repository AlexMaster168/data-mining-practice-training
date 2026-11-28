"""
Курсовий проект, частина 2. Завдання 1 — модель регресії «ефективність від дозування» (Med.csv).

Варіант SN = 16 (парний) -> DecisionTreeRegressor.
Для порівняння (не обов'язково) також навчено KNeighborsRegressor (непарний варіант).
Оцінка якості: MAE, RMSE, R² на тестовій вибірці 80/20 та крос-валідацією «leave-one-out»
(вибірка мала — 50 точок, тому одного розбиття недостатньо для надійної оцінки).
Інтерполяція: ефективність при дозуванні 61.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.model_selection import train_test_split, cross_val_predict, LeaveOneOut, GridSearchCV  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
IMG = HERE / "images"
RES = HERE / "results"
IMG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
SN = 16
SEED = 42 + SN
DOSE = 61
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "figure.dpi": 110})


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))), "R²": r2_score(y, p)}


if __name__ == "__main__":
    log = []

    def out(s=""):
        print(s)
        log.append(str(s))

    df = pd.read_csv(HERE / "Med.csv")
    out(f"Med.csv: {df.shape[0]} рядків, колонки {list(df.columns)}; пропусків: {int(df.isnull().sum().sum())}")
    out(f"Дозування {df.Dosage.min()}…{df.Dosage.max()} з кроком 2; ефективність {df.Effectiveness.min()}…"
        f"{df.Effectiveness.max()}")
    X, y = df[["Dosage"]].values, df["Effectiveness"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    # Параметри моделей підбираються крос-валідацією лише на навчальній вибірці
    models = {
        "DecisionTreeRegressor (варіант 16)": GridSearchCV(
            DecisionTreeRegressor(random_state=SEED),
            {"max_depth": [2, 3, 4, 5, 6, None], "min_samples_leaf": [1, 2, 3]},
            cv=5, scoring="neg_mean_absolute_error"),
        "KNeighborsRegressor (порівняння)": GridSearchCV(
            KNeighborsRegressor(), {"n_neighbors": [1, 2, 3, 4, 5, 7], "weights": ["uniform", "distance"]},
            cv=5, scoring="neg_mean_absolute_error"),
    }
    rows, grid = [], np.linspace(0, 102, 1021).reshape(-1, 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(X_train, y_train, s=30, color="#b4b4b4", label="Навчальна вибірка", zorder=3)
    ax.scatter(X_test, y_test, s=55, facecolor="none", edgecolor="#191919", lw=1.4,
               label="Тестова вибірка", zorder=4)
    for (name, gs), c, ls in zip(models.items(), ("#257de0", "#f47230"), ("-", "--")):
        gs.fit(X_train, y_train)
        best = gs.best_estimator_
        m_test = metrics(y_test, best.predict(X_test))
        loo = cross_val_predict(best, X, y, cv=LeaveOneOut())
        m_loo = metrics(y, loo)
        pred61 = float(best.fit(X, y).predict([[DOSE]])[0])  # фінальна модель — на всіх даних
        out(f"\n=== {name} ===\nпараметри: {gs.best_params_}")
        out("тест 80/20: " + ", ".join(f"{k} = {v:.3f}" for k, v in m_test.items()))
        out("LOO-CV:     " + ", ".join(f"{k} = {v:.3f}" for k, v in m_loo.items()))
        out(f"ефективність при дозуванні {DOSE}: {pred61:.2f}")
        rows.append({"модель": name, "параметри": str(gs.best_params_),
                     **{f"{k} (тест)": round(v, 3) for k, v in m_test.items()},
                     **{f"{k} (LOO)": round(v, 3) for k, v in m_loo.items()},
                     f"прогноз при {DOSE}": round(pred61, 2)})
        ax.plot(grid, best.predict(grid), color=c, ls=ls, lw=2, label=name.split(" ")[0])
        ax.plot(DOSE, pred61, "o", ms=9, color=c, mec="white", mew=1.5, zorder=5)
    lin = float(np.interp(DOSE, df.Dosage, df.Effectiveness))
    out(f"\nДовідково: лінійна інтерполяція між сусідніми точками (60 -> 50, 62 -> 40) дає {lin:.1f}")
    ax.axvline(DOSE, color="#666666", ls=":", lw=1)
    ax.annotate(f"дозування {DOSE}", (DOSE, 103), xytext=(4, 0), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Дозування (Dosage)")
    ax.set_ylabel("Ефективність (Effectiveness)")
    ax.set_title("Регресійні моделі ефективності препарату")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(IMG / "regression.png", bbox_inches="tight")
    plt.close(fig)

    res = pd.DataFrame(rows)
    res.to_csv(RES / "comparison.csv", index=False, encoding="utf-8-sig")
    (RES / "protocol.txt").write_text("\n".join(log), encoding="utf-8")
