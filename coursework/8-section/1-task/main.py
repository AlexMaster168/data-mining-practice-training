"""
Завдання 8.1 — кластеризація Iris алгоритмом K-Means зі стандартизацією ознак (п. 8.2,
Лістинг 8.1): дослідження датасету, пропуски, вибір K, масштабування, кластеризація,
оцінка точності, графіки з вірними мітками та з результатами кластеризації.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import dm_library as dm
import kmeans_common as kc

IMG = dm.out_dir(__file__, "images")
RES = dm.out_dir(__file__, "results")

if __name__ == "__main__":
    print("------------------\nЗавдання 8.1\n------------------")
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    print(f"Рядків: {df.shape[0]}, колонок: {df.shape[1]}; ознаки: {list(df.columns)}")
    print("Пропусків:", int(df.isnull().sum().sum()))
    X = StandardScaler().fit_transform(df)
    print("Після стандартизації: середні ≈", X.mean(0).round(3), "СКВ ≈", X.std(0).round(3))

    wcss, sil = kc.elbow_silhouette(X)
    k_elbow, k_sil = kc.plot_elbow_silhouette(wcss, sil, "Вибір K (дані стандартизовані)", IMG / "8_1_elbow.png")
    print(f"K за правилом ліктя = {k_elbow}; K за силуетом = {k_sil}")
    K = 3  # правило ліктя (рис. 8.1) і відома кількість видів ірису
    model = kc.kmeans(X, K)
    q, y_al = kc.quality(X, iris.target, model.labels_)
    print(f"K = {K}: inertia = {model.inertia_:.2f}; accuracy = {q['accuracy']:.3f}; ARI = {q['ARI']:.3f}; "
          f"silhouette = {q['silhouette']:.3f}")
    print("Розміри кластерів:", pd.Series(model.labels_).value_counts().sort_index().to_dict())
    dm.save_table(pd.DataFrame([{"дані": "стандартизовані", "K": K, "inertia": model.inertia_, **q}]),
                  RES / "table_8_1", floatfmt=".3f")
    dm.save_table(pd.DataFrame({"K": list(kc.K_RANGE), "WCSS": wcss, "silhouette": sil}),
                  RES / "elbow_silhouette", floatfmt=".3f")
    kc.plot_true_vs_pred(df, iris.target, y_al, iris.target_names,
                         f"K-Means зі стандартизацією: accuracy = {q['accuracy']:.3f}", IMG / "8_1_true_vs_pred.png")
