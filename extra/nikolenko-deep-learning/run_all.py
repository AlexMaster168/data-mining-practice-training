"""Запуск усіх прикладів за книгою Николенка по главах.
Використання:  python run_all.py          — усі глави (≈ 1.5–2 год на CPU)
               python run_all.py 2 3      — лише глави 2 і 3
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = sorted(ROOT.glob("ch[0-9][0-9]_*/[0-9][0-9]_*.py"))

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    chapters = {f"{int(a):02d}" for a in sys.argv[1:]}
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    failed = []
    for s in SCRIPTS:
        ch = s.parent.name[2:4]
        if chapters and ch not in chapters:
            continue
        t0 = time.time()
        r = subprocess.run([sys.executable, str(s)], cwd=s.parent, env=env, capture_output=True, text=True,
                           encoding="utf-8")
        print(f"[{'OK ' if r.returncode == 0 else 'ERR'}] {s.relative_to(ROOT)}  ({time.time() - t0:.0f} с)", flush=True)
        if r.returncode:
            failed.append(s)
            print(r.stderr[-2000:])
    print(f"\nГотово. Помилок: {len(failed)}")
    sys.exit(1 if failed else 0)
