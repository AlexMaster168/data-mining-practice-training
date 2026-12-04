"""
Глава 9.2. Марковські процеси прийняття рішень і динамічне програмування.
Сітковий світ 6×8: стіни, «пастка» (−10), ціль (+10), кожен крок −0.1, з ймовірністю 0.2 агент «ковзає»
в перпендикулярний бік. Розв'язуємо рівняння Беллмана:
  * ітерація за цінностями: V(s) ← max_a Σ p(s'|s,a)·[r + γ·V(s')];
  * ітерація за стратегіями: оцінка стратегії + жадібне покращення.
Порівнюємо швидкість збіжності та вплив коефіцієнта дисконтування γ на оптимальну стратегію.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import common as C  # noqa: E402

T = C.Task(__file__)
H, W = 6, 8
WALLS = {(1, 1), (1, 2), (1, 3), (3, 4), (4, 4), (2, 6), (3, 6)}
GOAL, TRAP, START = (0, 7), (2, 7), (5, 0)
ACTS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # ↑ → ↓ ←
ARROW = "↑→↓←"
SLIP, STEP_R = 0.2, -0.1


def states():
    return [(r, c) for r in range(H) for c in range(W) if (r, c) not in WALLS]


def move(s, a):
    r, c = s[0] + ACTS[a][0], s[1] + ACTS[a][1]
    return s if not (0 <= r < H and 0 <= c < W) or (r, c) in WALLS else (r, c)


def transitions(s, a):
    """Список (ймовірність, наступний стан, нагорода)."""
    out = []
    for aa, p in ((a, 1 - SLIP), ((a + 1) % 4, SLIP / 2), ((a + 3) % 4, SLIP / 2)):
        s2 = move(s, aa)
        r = STEP_R + (10 if s2 == GOAL else -10 if s2 == TRAP else 0)
        out.append((p, s2, r))
    return out


def terminal(s):
    return s in (GOAL, TRAP)


def q_values(V, s, gamma):
    return [sum(p * (r + gamma * (0 if terminal(s2) else V[s2])) for p, s2, r in transitions(s, a)) for a in range(4)]


def value_iteration(gamma, tol=1e-6):
    V = {s: 0.0 for s in states()}
    deltas = []
    while True:
        delta = 0
        for s in states():
            if terminal(s):
                continue
            v = max(q_values(V, s, gamma))
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        deltas.append(delta)
        if delta < tol:
            break
    pi = {s: int(np.argmax(q_values(V, s, gamma))) for s in states() if not terminal(s)}
    return V, pi, deltas


def policy_iteration(gamma):
    pi = {s: 0 for s in states() if not terminal(s)}
    V = {s: 0.0 for s in states()}
    improvements = 0
    while True:
        for _ in range(500):  # оцінка стратегії ітеративно
            for s in pi:
                V[s] = sum(p * (r + gamma * (0 if terminal(s2) else V[s2])) for p, s2, r in transitions(s, pi[s]))
        stable = True
        for s in pi:
            best = int(np.argmax(q_values(V, s, gamma)))
            if best != pi[s]:
                pi[s], stable = best, False
        improvements += 1
        if stable:
            return V, pi, improvements


def draw(ax, V, pi, title):
    M = np.full((H, W), np.nan)
    for s, v in V.items():
        M[s] = v
    im = ax.imshow(M, cmap="RdYlBu", vmin=-10, vmax=10)
    for (r, c) in WALLS:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color=C.INK))
    for s, a in pi.items():
        ax.text(s[1], s[0], ARROW[a], ha="center", va="center", fontsize=13)
    ax.text(GOAL[1], GOAL[0], "+10", ha="center", va="center", fontweight="bold")
    ax.text(TRAP[1], TRAP[0], "−10", ha="center", va="center", fontweight="bold", color="white")
    ax.text(START[1], START[0] + 0.32, "старт", ha="center", va="center", fontsize=7)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    return im


if __name__ == "__main__":
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, gamma in zip(axes, (0.5, 0.9, 0.99)):
        V, pi, deltas = value_iteration(gamma)
        V2, pi2, impr = policy_iteration(gamma)
        same = sum(pi[s] == pi2[s] for s in pi) / len(pi)
        rows.append({"γ": gamma, "ітерацій value iteration": len(deltas), "покращень policy iteration": impr,
                     "збіг стратегій": same, "V(старт)": V[START]})
        im = draw(ax, V, pi, f"γ = {gamma}: V*(s) і оптимальна стратегія")
    fig.colorbar(im, ax=axes, shrink=0.8, label="V*(s)")
    T.save(fig, "gridworld")
    df = pd.DataFrame(rows)
    T.table(df, "summary", ".3f")
    T.log(df.to_string(index=False))
    _, _, deltas = value_iteration(0.9)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.semilogy(deltas, color=C.BLUE)
    ax.set_xlabel("ітерація")
    ax.set_ylabel("max |ΔV|")
    ax.set_title("Збіжність ітерації за цінностями (γ = 0.9): стискаюче відображення")
    T.save(fig, "convergence")
    T.close()
