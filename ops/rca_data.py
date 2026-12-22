"""RCAEval 数据：从 Hugging Face 镜像下载，还原成 `rcaeval-agent export` 认的目录，再补齐它要的派生文件。

为什么这么绕：服务器访问 Zenodo、Figshare 都被拒绝（403），本机下载和上传都太慢；只有 hf-mirror.com 能用。
Hugging Face 版每个案例只有注入时间、指标、日志、链路四个文件，导出还要日志模板计数（logts.csv、cluster_info.json）
和链路的报错、变慢序列（tracets_err.csv、tracets_lat.csv）。这几个用 RCAEval 自带的 `derive_case` 算。
**它的说明写明：这样算出来的和官方发布的数值不完全一样**（报错的算法、变慢的基准、日志模板的设置），
所以这里的分数只能在同一份数据上互相比（我们的 Agent、参考 Agent、BARO），不能直接和论文里的数字比。

用 RCAEval 的环境跑（要 pandas、pyarrow、drain3），并且用 -I，从别的目录跑，不加载数据目录里的任何东西：

  python -I ops/rca_data.py download <files.json> <下载目录> re2ss re3ss re3tt re2ob re3ob
  python -I ops/rca_data.py build <下载目录> <data 目录> re2ss ...

files.json 是镜像的文件列表（/api/datasets/phamquiluan/RCAEval/tree/main?recursive=true）。
"""
import json
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

MIRROR = "https://hf-mirror.com/datasets/phamquiluan/RCAEval/resolve/main/"
SUBSETS = {"re2ob": "RE2/RE2-OB", "re2ss": "RE2/RE2-SS", "re2tt": "RE2/RE2-TT", "re3ob": "RE3/RE3-OB", "re3ss": "RE3/RE3-SS", "re3tt": "RE3/RE3-TT"}
FILES = {"inject_time.txt", "metrics.parquet", "logs.parquet", "traces.parquet"}
AGENT = {"User-Agent": "Mozilla/5.0 (compatible; dataset-fetch)"}     # 镜像拒绝 Python 默认的 User-Agent


def wanted(files, prefixes):
    for f in files:
        p = PurePosixPath(f["path"])
        if len(p.parts) == 2 and p.name in FILES and p.parts[0].split("_")[0] in prefixes and ".." not in p.parts:
            yield f


def fetch(f, out):
    dest = out / f["path"]
    if dest.exists() and dest.stat().st_size == f["size"]:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    error = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(MIRROR + f["path"], headers=AGENT), timeout=120) as r, open(tmp, "wb") as w:
                while chunk := r.read(1 << 20):
                    w.write(chunk)
            if tmp.stat().st_size == f["size"]:
                tmp.replace(dest)
                return f["size"]
            error = f"大小不对：{tmp.stat().st_size} / {f['size']}"
        except OSError as e:
            error = repr(e)[:200]
        time.sleep(2 ** attempt * 3)
    raise RuntimeError(f"{f['path']} 下载失败：{error}")


def download(listing, out, prefixes):
    files = list(wanted(json.loads(Path(listing).read_text()), set(prefixes)))
    total = sum(f["size"] for f in files)
    print(f"{len(files)} 个文件，共 {total / 1e9:.2f} GB", flush=True)
    done = 0
    with ThreadPoolExecutor(4) as pool:
        for n, got in enumerate(pool.map(lambda f: fetch(f, Path(out)), files), 1):
            done += got
            if n % 50 == 0 or n == len(files):
                print(f"{n}/{len(files)}，这次下了 {done / 1e9:.2f} GB", flush=True)


def place(name):
    """re3tt_ts-route-service_f3_1_2 → RE3/RE3-TT/ts-route-service_f3_1/2，和 Zenodo 版的目录一样（案例名里带着答案，只有导出前用）。"""
    subset, service, fault, *rest = name.split("_")
    return Path(SUBSETS[subset]) / "_".join([service, fault, *rest[:-1]]) / rest[-1]


def build_case(case, dest):
    import pandas as pd
    from RCAEval.convert.derive import derive_case

    if (dest / "simple_metrics.csv").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "inject_time.txt").write_text((case / "inject_time.txt").read_text())
    if (case / "logs.parquet").exists():
        logs = pd.read_parquet(case / "logs.parquet")
        if logs["timestamp"].max() < 1e11:          # 镜像里是秒，derive_case 按纳秒算
            logs["timestamp"] = logs["timestamp"].astype("int64") * 1_000_000_000
        logs.to_csv(dest / "logs.csv", index=False)
    if (case / "traces.parquet").exists():
        pd.read_parquet(case / "traces.parquet").to_csv(dest / "traces.csv", index=False)
    if (dest / "logs.csv").exists() or (dest / "traces.csv").exists():
        derive_case(str(dest))
    part = dest / "simple_metrics.csv.part"
    pd.read_parquet(case / "metrics.parquet").to_csv(part, index=False)
    part.replace(dest / "simple_metrics.csv")       # 最后写、写完才改名：有它才算这个案例做完了


def build(src, data, prefixes, workers=4, keep_free=4e9):
    cases = sorted(d for d in Path(src).iterdir() if d.is_dir() and d.name.split("_")[0] in prefixes)
    Path(data).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(build_case, c, Path(data) / place(c.name)) for c in cases]
        for n, job in enumerate(as_completed(jobs), 1):
            job.result()
            if shutil.disk_usage(data).free < keep_free:        # 展开后比压缩包大十倍左右，别把盘写满
                pool.shutdown(cancel_futures=True)
                raise SystemExit(f"磁盘只剩不到 {keep_free / 1e9:.0f} GB，停在 {n}/{len(cases)}")
            if n % 20 == 0 or n == len(cases):
                print(f"{n}/{len(cases)}", flush=True)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "download":
        download(args[0], args[1], args[2:])
    elif mode == "build":
        build(args[0], args[1], args[2:])
