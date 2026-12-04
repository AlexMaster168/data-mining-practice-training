"""
Завдання 8.2 — кластеризація Iris алгоритмом K-Means БЕЗ стандартизації; висновок щодо
необхідності масштабування. Для додаткових балів — вибір K за коефіцієнтом силуету та
порівняння з правилом ліктя (на обох варіантах даних).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import dm_library as dm
import kmeans_common as kc

IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")

if __name__ == "__main__":
    print("------------------\nЗавдання 8.2\n------------------")
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    print("Діапазони ознак (без масштабування):")
    print((df.max() - df.min()).round(2).to_string())
    variants = {"без стандартизації": df.values, "стандартизовані": StandardScaler().fit_transform(df)}

    rows, curves = [], {}
    for name, X in variants.items():
        wcss, sil = kc.elbow_silhouette(X)
        curves[name] = (wcss, sil)
        k_elbow = kc.elbow_k(wcss)
        k_sil = list(kc.K_RANGE)[1:][int(np.nanargmax(sil[1:]))]
        for K in sorted({3, k_sil}):
            m = kc.kmeans(X, K)
            q, y_al = kc.quality(X, iris.target, m.labels_)
            rows.append({"дані": name, "K лікоть": k_elbow, "K силует": k_sil, "K": K, **q})
            print(f"{name:20} K={K}: accuracy={q['accuracy']:.3f}, ARI={q['ARI']:.3f}, silhouette={q['silhouette']:.3f}")
            if name == "без стандартизації" and K == 3:
                kc.plot_true_vs_pred(df, iris.target, y_al, iris.target_names,
                                     f"K-Means без стандартизації: accuracy = {q['accuracy']:.3f}",
                                     IMG / "8_2_true_vs_pred.png")
    kc.plot_elbow_silhouette(*curves["без стандартизації"], "Вибір K (дані без стандартизації)",
                             IMG / "8_2_elbow_silhouette.png")
    df_res = pd.DataFrame(rows)
    dm.save_table(df_res, RES / "table_8_2", floatfmt=".3f")

    # Порівняння: силует для обох варіантів даних
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for (name, (wcss, sil)), c in zip(curves.items(), (dm.C_ORANGE, dm.C_BLUE)):
        ax.plot(list(kc.K_RANGE)[1:], sil[1:], "o-", color=c, label=name)
    ax.set_xlabel("K")
    ax.set_ylabel("Коефіцієнт силуету")
    ax.set_title("Силует: вплив стандартизації")
    ax.set_xticks(list(kc.K_RANGE)[1:])
    ax.legend()
    dm.save_fig(fig, IMG / "8_2_silhouette_compare.png")
