"""Запускає всі завдання по черзі та перегенеровує графіки (images/) і таблиці (results/).
Використання:  python run_all.py            — усі завдання
               python run_all.py 3 6        — лише розділи 3 та 6
               python run_all.py kp         — лише курсовий проект, частина 2
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = sorted(ROOT.glob("[1-8]-section/*/main.py")) + sorted(ROOT.glob("scikit-learn&pandas/4-section*/*/main.py"))

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sections = set(sys.argv[1:])
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    failed = []
    for script in TASKS:
        section = "kp" if script.parent.parent.name.startswith("4-section(") else script.parent.parent.name.split("-")[0]
        if sections and section not in sections:
            continue
        rel = script.relative_to(ROOT)
        t0 = time.time()
        r = subprocess.run([sys.executable, str(script)], cwd=script.parent, env=env,
                           capture_output=True, text=True, encoding="utf-8")
        status = "OK " if r.returncode == 0 else "ERR"
        print(f"[{status}] {rel}  ({time.time() - t0:.1f} с)")
        if r.returncode:
            failed.append(rel)
            print(r.stderr[-2000:])
    print(f"\nГотово. Помилок: {len(failed)}")
    sys.exit(1 if failed else 0)
