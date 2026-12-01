import json, sys, re, math, collections

omi_path, gsm_path, hist_path = sys.argv[1:4]
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
omi, gsm = load(omi_path), load(gsm_path)
print("n:", len(omi), len(gsm))
acc = lambda r: sum(x["correct"] for x in r)
print(f"03 acc {acc(omi)}/{len(omi)} = {acc(omi)/len(omi):.2%}")
print(f"02 acc {acc(gsm)}/{len(gsm)} = {acc(gsm)/len(gsm):.2%}")

# paired comparison 02 vs 03
assert all(a["question"] == b["question"] for a, b in zip(omi, gsm))
both = sum(a["correct"] and b["correct"] for a, b in zip(omi, gsm))
only03 = sum(a["correct"] and not b["correct"] for a, b in zip(omi, gsm))
only02 = sum(b["correct"] and not a["correct"] for a, b in zip(omi, gsm))
neither = len(omi) - both - only03 - only02
print(f"both {both} | only03 {only03} | only02 {only02} | neither {neither}")
# exact McNemar (binomial two-sided)
n = only03 + only02; k = min(only03, only02)
p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
print(f"McNemar exact p = {min(p,1):.2e}")

# format stats for 03
ends = sum("####" in r["output"] for r in omi)
nopred = sum(r["pred"] is None for r in omi)
lens = sorted(len(r["output"]) for r in omi)
print(f"03 outputs with ####: {ends}/{len(omi)} | no pred: {nopred} | output chars median {lens[len(lens)//2]} max {lens[-1]}")
lens2 = sorted(len(r["output"]) for r in gsm)
print(f"02 output chars median {lens2[len(lens2)//2]}")
# truncated (likely hit max tokens): no #### and long
trunc = [r for r in omi if "####" not in r["output"]]
print("03 without ####:", len(trunc), "correct among them:", sum(r["correct"] for r in trunc))

# wrong cases: how far off
wrong = [r for r in omi if not r["correct"]]
def f(x):
    try: return float(x)
    except: return None
close = sum(1 for r in wrong if f(r["pred"]) is not None and f(r["gold"]) and abs(f(r["pred"]) - f(r["gold"])) / abs(f(r["gold"])) < 0.1)
print(f"wrong: {len(wrong)} | within 10% of gold: {close}")
# does the #### answer differ from the last number in the reasoning body?
mismatch = 0
for r in wrong:
    body = r["output"].split("####")[0]
    m = re.search(r"answer is\s*:?\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", body)
    if m and "####" in r["output"] and m.group(1).replace(",", "").rstrip(".") != (r["pred"] or ""):
        mismatch += 1
print("wrong where 'answer is X' != #### value:", mismatch)

h = json.load(open(hist_path))
print("\ntrain loss:", [(s, round(l, 3)) for s, l in zip(h["step"], h["train_loss"])])
print("val loss:", [(s, round(l, 3)) for s, l in zip(h["val_step"], h["val_loss"])])

print("\n=== Q1 03 output ===\n", omi[0]["output"][:800], "\n gold", omi[0]["gold"], "pred", omi[0]["pred"])
print("\n=== example fixed by 03 (02 wrong) ===")
for a, b in zip(omi, gsm):
    if a["correct"] and not b["correct"]:
        print("Q:", a["question"][:300]); print("02:", b["output"][:400]); print("03:", a["output"][:600]); break
print("\n=== a few 03 errors ===")
for r in wrong[:4]:
    print("-" * 60); print("Q:", r["question"][:400]); print("OUT:", r["output"][:700]); print("gold", r["gold"], "pred", r["pred"])
