import json, sys
p = sys.argv[1]; nb = json.load(open(p))
def sub(old, new):
    hits = [c for c in nb["cells"] if old in c["source"]]
    assert len(hits) == 1, old[:80]
    hits[0]["source"] = hits[0]["source"].replace(old, new)
sub('''!nvidia-smi
!pip install''', '''import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # less memory fragmentation; must be set before torch uses the GPU

!nvidia-smi
!pip install''')
sub('''MICRO_BATCH = 4
GRAD_ACCUM  = 4''', '''MICRO_BATCH = 2                       # 4 ran out of GPU memory: these solutions are longer than GSM8K's
GRAD_ACCUM  = 8                       # 2 x 8 = 16, the same effective batch as notebook 02''')
sub("effective batch = 4 × 4 = 16 |", "effective batch = 2 × 8 = 16 (same as notebook 02) |")
json.dump(nb, open(p, "w"), indent=1)
