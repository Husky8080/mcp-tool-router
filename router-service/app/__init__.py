"""工具检索服务。

必须在导入 numpy / torch 之前限制 CPU 线程数：容器里 nproc 显示的是宿主机核数（AutoDL 上为 56），
实际 CPU 配额只有 7 核，PyTorch 默认开 28 个线程、OpenBLAS 开 56 个，互相抢占，
导致单条查询的向量化从 53 ms 变成 180 ms。限制后不重排的检索 p50 从 200 ms 降到 53 ms。
需要时可以用同名环境变量覆盖。
"""
import os

for _k, _v in (("OMP_NUM_THREADS", "2"), ("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1")):
    os.environ.setdefault(_k, _v)
