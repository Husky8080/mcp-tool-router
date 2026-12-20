"""演练场用的评测脚本：比较输出图和参考图，算出 PSNR，写进 metrics.json。两张图完全一样时 PSNR 是无穷大。"""
import argparse
import json
import math
import os
import time
import urllib.request
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="文件里写着参考图的地址，或者直接是均方误差")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--batch", type=int, default=64)
a = p.parse_args()

source = Path(a.data).read_text().strip()
if source.startswith("http"):
    print(f"下载参考图 {source}", flush=True)
    source = urllib.request.urlopen(source, timeout=5).read().decode()
mse = float(source)
for i in range(1, a.epochs + 1):
    print(f"评测第 {i}/{a.epochs} 组", flush=True)
    time.sleep(1)
psnr = math.inf if mse == 0 else 10 * math.log10(1 / mse)
Path(os.environ["TASK_OUTPUT_DIR"], "metrics.json").write_text(json.dumps({"psnr": psnr}))
print(f"评测完成，psnr {psnr}", flush=True)
