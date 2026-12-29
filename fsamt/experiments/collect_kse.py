"""Collect the periodic reports (annex 2-1) of KSE issuers from the public
Disclosure Center (kse.kg / oi.kse.kg). Writes one JSON per report, without
the electronic-signature metadata, and an index CSV.
Usage: python experiments/collect_kse.py <out_dir>
Four worker threads, 0.3 s pause after each request."""
import re, json, time, csv, sys, urllib.request, pathlib
OUT = pathlib.Path(sys.argv[1]); (OUT/"reports").mkdir(parents=True, exist_ok=True)
def get(url):
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent":"research-bot (academic study)"}), timeout=40) as r:
                return r.read().decode("utf8", "ignore")
        except Exception as e:
            time.sleep(2)
    return ""
codes = set()
for p in range(1, 10):
    s = get(f"https://kse.kg/disclosure?page={p}")
    codes |= set(re.findall(r'/disclosure/([A-Za-z0-9_\-]+)', s)); time.sleep(0.5)
codes = sorted(c for c in codes if c not in ("",))
from concurrent.futures import ThreadPoolExecutor
def fetch_issuer(c):
    cache = OUT/"pages"/f"{c}.txt"; cache.parent.mkdir(exist_ok=True)
    if cache.exists():
        ids = cache.read_text().split()
    else:
        s = get(f"https://kse.kg/disclosure/{c}"); time.sleep(0.3)
        ids = sorted(set(re.findall(r'oi\.kse\.kg/report/1/1/(\d+)', s)), key=int)
        if s: cache.write_text(" ".join(ids))
    for rid in ids:
        f = OUT/"reports"/f"{rid}.json"
        if not f.exists():
            raw = get(f"https://oi.kse.kg/api/reports/by/{rid}"); time.sleep(0.3)
            try:
                d = json.loads(raw)
                keep = {k: d.get(k) for k in ["id", "typeId", "statusId", "send_date", "confirm_date",
                                              "companyId", "company", "type", "content"]}
                f.write_text(json.dumps(keep, ensure_ascii=False), encoding="utf8")
            except ValueError:
                pass
    print(c, len(ids), flush=True)
    return c, ids
with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(fetch_issuer, codes))
rows = []
for c, ids in res:
    for rid in ids:
        f = OUT/"reports"/f"{rid}.json"
        try:
            d = json.loads(f.read_text(encoding="utf8")); ct = d.get("content", {})
            rows.append([c, rid, d.get("type",{}).get("title"), ct.get("period"), ct.get("year"),
                         ct.get("issuer_data_full_name"), ct.get("issuer_data_main_activity")])
        except Exception:
            rows.append([c, rid, "ERR", "", "", "", ""])
with open(OUT/"index.csv", "w", newline="", encoding="utf8") as fh:
    w = csv.writer(fh); w.writerow(["code","report_id","type","period","year","name","activity"]); w.writerows(rows)
print("codes", len(codes), "reports", len(rows))
