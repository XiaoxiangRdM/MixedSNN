import os
import re
import numpy as np
from collections import defaultdict

# ---------- Configuration ----------
BASE_DIR = "./outputs/result_syn/MNAR"
FILE_PATTERN = "proportion_seed_{seed}.txt"   # seed will be substituted
SEEDS = range(10)                              # adjust to your actual seed range, e.g. range(0,10)
OUTPUT_FILE = "./outputs/result_syn/MNAR/proportion_summary.txt"

# ---------- Storage ----------
# data[level] -> list of prop values (as percentages, e.g. 0.26)
data = defaultdict(list)
parsed_count = defaultdict(int)  # number of successfully parsed files per level

# ---------- Regex: match "Level <name>: count <int>, prop <float>%" ----------
pattern = re.compile(r"^Level\s+(\S+):\s+count\s+\d+,\s+prop\s+([0-9.]+)%")

# ---------- Read all files ----------
for seed in SEEDS:
    fpath = os.path.join(BASE_DIR, FILE_PATTERN.format(seed=seed))
    if not os.path.exists(fpath):
        print(f"[Warning] File not found: {fpath}")
        continue

    with open(fpath, "r") as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                level = m.group(1)
                prop_val = float(m.group(2))   # numeric value, e.g. 0.26
                data[level].append(prop_val)
                parsed_count[level] += 1

# ---------- Compute statistics and write summary ----------
with open(OUTPUT_FILE, "w") as f:
    f.write("===== Proportion Summary (MNAR) =====\n")
    f.write(f"Statistics: mean ± sample std (ddof=1) over {len(SEEDS)} seeds\n")
    f.write(f"Seeds: {list(SEEDS)}\n\n")

    for level in sorted(data.keys()):
        values = np.array(data[level])
        n = len(values)
        if n == 0:
            f.write(f"  {level:15s} | NO DATA\n")
            continue

        mean_val = values.mean()
        std_val = values.std(ddof=1)   # sample standard deviation

        f.write(
            f"  {level:15s} | n={n}/{len(SEEDS)} | "
            f"prop% mean: {mean_val:.4f}% | std: {std_val:.4f}%\n"
        )

print(f"[Done] Summary written to {OUTPUT_FILE}")