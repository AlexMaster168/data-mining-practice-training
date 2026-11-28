"""
Завантаження свіжих dataset 10 криптовалют із CoinGecko (публічний API, без ключа)
у тому самому форматі, що й CSV-експорт сайту (п. 6.3 посібника):
    snapped_at,price,market_cap,total_volume

Обмеження безкоштовного API: доступні лише останні 365 днів історії.
Запуск:  python 6-section/datasets/download_coingecko.py
"""
import csv
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent / "crypto_coins"
COINS = [  # (файл, id на CoinGecko) — той самий набір, що й у табл. 6.1
    ("0_bitcoin.csv", "bitcoin"),
    ("1_ethereum.csv", "ethereum"),
    ("2_tether.csv", "tether"),
    ("3_bnb_usd.csv", "binancecoin"),
    ("4_solana.csv", "solana"),
    ("5_lido_staked.csv", "staked-ether"),
    ("6_xrp.csv", "ripple"),
    ("7_usdc.csv", "usd-coin"),
    ("8_dodecoin.csv", "dogecoin"),
    ("9_cardano.csv", "cardano"),
]
URL = "https://api.coingecko.com/api/v3/coins/{id}/market_chart?vs_currency=usd&days=365&interval=daily"


def fetch(coin_id, retries=5):
    req = urllib.request.Request(URL.format(id=coin_id), headers={"User-Agent": "dm-coursework/1.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:  # rate limit — чекаємо і пробуємо ще
                time.sleep(30 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Не вдалося завантажити {coin_id}")


def to_rows(data):
    rows = {}
    for key in ("prices", "market_caps", "total_volumes"):
        for ms, v in data[key]:
            day = datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d 00:00:00 UTC")
            rows.setdefault(day, {})[key] = v
    return [(d, r.get("prices"), r.get("market_caps"), r.get("total_volumes")) for d, r in sorted(rows.items())]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for i, (file, coin_id) in enumerate(COINS):
        if i:
            time.sleep(13)  # публічний API: ~5 запитів/хв
        rows = to_rows(fetch(coin_id))
        with open(OUT / file, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["snapped_at", "price", "market_cap", "total_volume"])
            w.writerows(rows)
        print(f"{file:20} {rows[0][0][:10]} … {rows[-1][0][:10]}  ({len(rows)} днів)")
