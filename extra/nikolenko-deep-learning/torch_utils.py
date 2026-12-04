"""Спільний цикл навчання PyTorch-моделей (класифікація) для глав 4–5, 10."""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def evaluate(model, X, y, bs=2000):
    model.eval()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out = model(X[i:i + bs])
            loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
            correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return loss / len(X), correct / len(X)


def fit(model, opt, Xtr, ytr, Xte, yte, epochs=5, bs=128, log=print, l2=0.0, eval_every=None, max_steps=None):
    """Навчання з міні-батчами. Повертає історію: список словників (епоха/крок, loss і accuracy)."""
    hist, step, t0 = [], 0, time.time()
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        run_loss = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            out = model(Xtr[idx])
            loss = F.cross_entropy(out, ytr[idx])
            if l2:
                loss = loss + l2 * sum((p ** 2).sum() for name, p in model.named_parameters() if "weight" in name)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(idx)
            step += 1
            if eval_every and step % eval_every == 0:
                tl, ta = evaluate(model, Xte, yte)
                model.train()  # evaluate() перемикає в eval(): повертаємо режим навчання (BN, dropout)
                hist.append({"step": step, "train_loss_batch": loss.item(), "test_loss": tl, "test_acc": ta})
            if max_steps and step >= max_steps:
                break
        if not eval_every:
            trl, tra = evaluate(model, Xtr[:10000], ytr[:10000])
            tl, ta = evaluate(model, Xte, yte)
            hist.append({"epoch": ep + 1, "train_loss": trl, "train_acc": tra, "test_loss": tl, "test_acc": ta})
            log(f"    епоха {ep + 1}: train loss {trl:.4f} acc {tra:.4f} | test loss {tl:.4f} acc {ta:.4f} "
                f"({time.time() - t0:.0f} с)")
        if max_steps and step >= max_steps:
            break
    return hist


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class MLP(nn.Module):
    def __init__(self, sizes, act=nn.ReLU, dropout=0.0, batchnorm=False):
        super().__init__()
        layers = [nn.Flatten()]
        for a, b in zip(sizes[:-2], sizes[1:-1]):
            layers.append(nn.Linear(a, b))
            if batchnorm:
                layers.append(nn.BatchNorm1d(b))
            layers.append(act())
            if dropout:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(sizes[-2], sizes[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def smooth(v, k=20):
    v = np.asarray(v, float)
    if len(v) < k:
        return v
    return np.convolve(v, np.ones(k) / k, mode="valid")
