"""Спільна підготовка корпусу російської прози для глави 7."""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402

WORD = re.compile(r"[а-яё]+")


def tokenize(text):
    return WORD.findall(text.lower().replace("ё", "е"))


def corpus(max_vocab=20000, min_count=5):
    """Повертає (документи як списки id, автори, слово->id, id->слово, частоти)."""
    docs = C.classic_prose()
    toks = [tokenize(t) for _, t in docs]
    cnt = Counter(w for d in toks for w in d)
    vocab = [w for w, c in cnt.most_common(max_vocab) if c >= min_count]
    w2i = {w: i for i, w in enumerate(vocab)}
    ids = [np.array([w2i[w] for w in d if w in w2i], dtype=np.int64) for d in toks]
    freq = np.array([cnt[w] for w in vocab], dtype=np.float64)
    return ids, [a for a, _ in docs], w2i, vocab, freq


def neighbors(E, w2i, vocab, word, k=8):
    if word not in w2i:
        return []
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    sims = En @ En[w2i[word]]
    order = np.argsort(-sims)
    return [(vocab[i], float(sims[i])) for i in order[1:k + 1]]


def analogy(E, w2i, vocab, a, b, c, k=5):
    """a : b = c : ?  →  argmax cos(x, b − a + c) серед слів, крім a, b, c (3CosAdd)."""
    if not all(w in w2i for w in (a, b, c)):
        return []
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    q = En[w2i[b]] - En[w2i[a]] + En[w2i[c]]
    sims = En @ (q / np.linalg.norm(q))
    for w in (a, b, c):
        sims[w2i[w]] = -np.inf
    return [vocab[i] for i in np.argsort(-sims)[:k]]


PROBES = ["отец", "москва", "любовь", "лошадь", "деньги", "война", "красный", "сказал", "утро", "бог"]
ANALOGIES = [("отец", "мать", "сын", "дочь"), ("брат", "сестра", "сын", "дочь"), ("он", "она", "его", "ее"),
             ("мужчина", "женщина", "муж", "жена"), ("день", "ночь", "утро", "вечер"),
             ("пришел", "пришла", "сказал", "сказала"), ("один", "два", "первый", "второй"),
             ("большой", "маленький", "длинный", "короткий"), ("город", "города", "дом", "дома"),
             ("барин", "барыня", "князь", "княгиня")]
# Пари для перевірки схожості: (близькі, далекі)
RELATED = [("отец", "мать"), ("сын", "дочь"), ("день", "ночь"), ("лошадь", "конь"), ("деньги", "рубль"),
           ("город", "деревня"), ("глаза", "лицо"), ("чай", "вино"), ("война", "солдат"), ("утро", "вечер"),
           ("сказал", "ответил"), ("красный", "белый"), ("бог", "церковь"), ("князь", "граф"), ("письмо", "бумага")]
UNRELATED = [("отец", "вино"), ("сын", "бумага"), ("день", "князь"), ("лошадь", "письмо"), ("деньги", "утро"),
             ("город", "глаза"), ("чай", "война"), ("красный", "сказал"), ("бог", "рубль"), ("граф", "конь")]


def similarity_auc(E, w2i):
    """Частка пар (близька, далека), де близька має більшу косинусну схожість (AUC)."""
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    def cos(a, b):
        return float(En[w2i[a]] @ En[w2i[b]]) if a in w2i and b in w2i else None
    r = [s for s in (cos(a, b) for a, b in RELATED) if s is not None]
    u = [s for s in (cos(a, b) for a, b in UNRELATED) if s is not None]
    return np.mean([x > y for x in r for y in u]), np.mean(r), np.mean(u)


def hj_spearman(E, w2i):
    """Кореляція Спірмена між косинусною схожістю векторів і оцінками людей на датасеті HJ
    (російський переклад WordSim-353, RUSSE 2015, github.com/nlpub/russe-evaluation).
    Повертає (ρ, кількість пар, обидва слова яких є у словнику)."""
    import pandas as pd
    from scipy.stats import spearmanr
    p = C._download("https://raw.githubusercontent.com/nlpub/russe-evaluation/master/russe/evaluation/hj.csv",
                    C.DATA / "hj.csv")
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    sims, gold = [], []
    for w1, w2, score in pd.read_csv(p).itertuples(index=False):
        if w1 in w2i and w2 in w2i:
            sims.append(float(En[w2i[w1]] @ En[w2i[w2]]))
            gold.append(score)
    return spearmanr(sims, gold).statistic, len(sims)
