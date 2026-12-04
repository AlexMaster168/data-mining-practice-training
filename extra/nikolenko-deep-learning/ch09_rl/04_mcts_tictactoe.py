"""
Глава 9.4. «Бамбукова хлопавка»: AlphaGo і пошук по дереву Монте-Карло (MCTS).
Го на CPU не потягнемо, тому той самий алгоритм UCT — на хрестиках-ноликах, де відома ідеальна гра (мінімакс).
Кроки MCTS: вибір (UCB1 по дереву) → розширення → випадкова симуляція (rollout) → зворотне поширення результату.
  * сила гри залежно від кількості симуляцій: проти випадкового гравця і проти ідеального мінімаксу;
  * гра MCTS проти самого себе за достатнього бюджету закінчується нічиєю — як і має бути в ідеальній грі.
"""
import math
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
ONGOING, DRAW = 0, 3  # гравці позначаються 1 (X) і 2 (O)


def winner(b):
    for i, j, k in LINES:
        if b[i] and b[i] == b[j] == b[k]:
            return b[i]
    return ONGOING if 0 in b else DRAW


def moves(b):
    return [i for i in range(9) if b[i] == 0]


def play(b, m, p):
    b = list(b)
    b[m] = p
    return tuple(b)


@lru_cache(maxsize=None)
def minimax(b, p):
    """(оцінка для гравця p, найкращий хід) — ідеальна гра."""
    w = winner(b)
    if w != ONGOING:
        return (0 if w == DRAW else (1 if w == p else -1)), None
    best = (-2, None)
    for m in moves(b):
        v = -minimax(play(b, m, p), 3 - p)[0]
        if v > best[0]:
            best = (v, m)
    return best


class Node:
    def __init__(self, b, p, parent=None, move=None):
        self.b, self.p, self.parent, self.move = b, p, parent, move  # p — чий хід у цьому вузлі
        self.children = []
        self.untried = moves(b) if winner(b) == ONGOING else []
        self.n, self.w = 0, 0.0


def mcts(b, p, n_sim, rng, c=1.4):
    root = Node(b, p)
    for _ in range(n_sim):
        node = root
        while not node.untried and node.children:                                # 1) вибір за UCB1
            node = max(node.children, key=lambda ch: ch.w / ch.n + c * math.sqrt(math.log(node.n) / ch.n))
        if node.untried:                                                          # 2) розширення
            m = node.untried.pop(int(rng.integers(len(node.untried))))
            child = Node(play(node.b, m, node.p), 3 - node.p, node, m)
            node.children.append(child)
            node = child
        bb, pp = node.b, node.p                                                   # 3) випадкова симуляція
        while winner(bb) == ONGOING:
            ms = moves(bb)
            bb, pp = play(bb, ms[int(rng.integers(len(ms)))], pp), 3 - pp
        w = winner(bb)
        while node:                                                               # 4) зворотне поширення
            node.n += 1
            mover = 3 - node.p  # гравець, чий хід привів у цей вузол
            node.w += 0.5 if w == DRAW else (1.0 if w == mover else 0.0)
            node = node.parent
    return max(root.children, key=lambda ch: ch.n).move


def game(agent_x, agent_o, rng):
    b, p = (0,) * 9, 1
    while winner(b) == ONGOING:
        b = play(b, (agent_x if p == 1 else agent_o)(b, p, rng), p)
        p = 3 - p
    return winner(b)


def rnd(b, p, rng):
    ms = moves(b)
    return ms[int(rng.integers(len(ms)))]


def perfect(b, p, rng):
    return minimax(b, p)[1]


def match(agent, opp, games, rng):
    """Половину ігор агент грає хрестиками, половину — ноликами. Результат з погляду агента."""
    res = []
    for g in range(games):
        if g % 2 == 0:
            w = game(agent, opp, rng)
            me = 1
        else:
            w = game(opp, agent, rng)
            me = 2
        res.append("нічия" if w == DRAW else ("виграш" if w == me else "поразка"))
    return {k: res.count(k) / games for k in ("виграш", "нічия", "поразка")}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = []
    for n in (5, 20, 50, 200, 1000):
        agent = lambda b, p, r, n=n: mcts(b, p, n, r)  # noqa: E731
        row = {"симуляцій на хід": n}
        for opp_name, opp, games in (("випадковий", rnd, 100), ("мінімакс", perfect, 40)):
            for k, v in match(agent, opp, games, rng).items():
                row[f"vs {opp_name}: {k}"] = v
        rows.append(row)
        T.log(str(row))
    df = pd.DataFrame(rows)
    T.table(df, "strength", ".2f")
    big = lambda b, p, r: mcts(b, p, 1000, r)  # noqa: E731
    sp = [game(big, big, rng) for _ in range(20)]
    T.log(f"MCTS(1000) проти MCTS(1000), 20 ігор: нічиїх {sp.count(DRAW)}, перемог X {sp.count(1)}, перемог O {sp.count(2)}")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, opp in ((a1, "випадковий"), (a2, "мінімакс")):
        x = range(len(df))
        ax.stackplot(x, df[f"vs {opp}: виграш"], df[f"vs {opp}: нічия"], df[f"vs {opp}: поразка"],
                     colors=[C.BLUE, C.GREY, C.ORANGE], labels=["виграш", "нічия", "поразка"])
        ax.set_xticks(list(x), df["симуляцій на хід"])
        ax.set_xlabel("симуляцій MCTS на хід")
        ax.set_title(f"MCTS проти гравця «{opp}»")
        ax.legend(loc="lower right", fontsize=8)
    a1.set_ylabel("частка ігор")
    T.save(fig, "strength")
    T.close()
