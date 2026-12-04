"""
Глава 7.5. «Вгору і вниз від представлень слів»: від векторів слів до представлень документів.
Задача — визначення автора уривка (атрибуція) серед 5 письменників корпусу:
Достоєвський, Лєсков, Толстой, Чехов, Карамзін. Уривки по 150 слів; розбиття на train/test
за ТЕКСТАМИ (уривки одного твору не потрапляють в обидві частини — інакше витік).
  * мішок слів TF-IDF + логістична регресія;
  * середній вектор word2vec (з 01_word2vec.py) + логістична регресія;
  * символьні n-грами TF-IDF (2…4) — стилістичні ознаки нижче рівня слова.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402
import common as C  # noqa: E402
import text_utils as TU  # noqa: E402

T = C.Task(__file__)
C.seed_all()
AUTHORS = ["Достоевский Ф", "Лесков Н", "Толстой Л", "Чехов А", "Карамзин Н"]
CHUNK = 150

if __name__ == "__main__":
    texts, labels, groups = [], [], []
    for doc_id, (author, text) in enumerate(C.classic_prose()):
        if author not in AUTHORS:
            continue
        words = TU.tokenize(text)
        for k in range(0, len(words) - CHUNK + 1, CHUNK):
            texts.append(" ".join(words[k:k + CHUNK]))
            labels.append(AUTHORS.index(author))
            groups.append(doc_id)
    labels, groups = np.array(labels), np.array(groups)
    T.log(f"Уривків: {len(texts)}; по авторах: {np.bincount(labels).tolist()}; текстів: {len(set(groups))}")
    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(texts, labels, groups))
    w2v = np.load(C.DATA / "w2v_classic.npz")
    E, vocab = w2v["E"], list(w2v["vocab"])
    w2i = {w: i for i, w in enumerate(vocab)}

    def avg_vec(t):
        idx = [w2i[w] for w in t.split() if w in w2i]
        v = E[idx].mean(0)
        return v / (np.linalg.norm(v) + 1e-9)

    feats = {
        "TF-IDF слів + LogReg": TfidfVectorizer(max_features=30000, sublinear_tf=True),
        "середній word2vec + LogReg": None,
        "TF-IDF символьних 2–4-грам + LogReg": TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), max_features=60000, sublinear_tf=True),
    }
    rows, cms = [], {}
    for name, vec in feats.items():
        if vec is None:
            Xall = np.vstack([avg_vec(t) for t in texts])
            Xtr, Xte = Xall[tr], Xall[te]
        else:
            Xtr = vec.fit_transform([texts[i] for i in tr])
            Xte = vec.transform([texts[i] for i in te])
        clf = LogisticRegression(max_iter=3000, C=10, class_weight="balanced").fit(Xtr, labels[tr])
        pred = clf.predict(Xte)
        rows.append({"представлення": name, "accuracy": accuracy_score(labels[te], pred),
                     "macro-F1": f1_score(labels[te], pred, average="macro")})
        cms[name] = confusion_matrix(labels[te], pred, labels=range(len(AUTHORS)))
        T.log(f"{name}: accuracy {rows[-1]['accuracy']:.3f}, macro-F1 {rows[-1]['macro-F1']:.3f}")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".3f")
    T.log(f"Випадкове вгадування (найчастіший клас): {np.bincount(labels[te]).max() / len(te):.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    short = [a.split()[0] for a in AUTHORS]
    for ax, (name, cm) in zip(axes, cms.items()):
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(AUTHORS)):
            for j in range(len(AUTHORS)):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.6 else C.INK)
        ax.set_xticks(range(len(AUTHORS)), short, rotation=30)
        ax.set_yticks(range(len(AUTHORS)), short)
        ax.set_title(name, fontsize=10)
        ax.grid(False)
    fig.suptitle("Атрибуція автора: нормовані матриці помилок (рядки — справжній автор)", fontweight="bold")
    T.save(fig, "confusion")
    T.close()
