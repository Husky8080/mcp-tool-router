"""演练场用的训练脚本：真的在显卡上训练一个小网络，显存占用随 --batch 增长。"""
import argparse
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--batch", type=int, default=64)
a = p.parse_args()

with open(a.data) as f:
    seed = int(f.read())
print(f"读取数据 {a.data}，batch {a.batch}，PyTorch {torch.__version__}", flush=True)
torch.manual_seed(seed)
net = torch.nn.Sequential(torch.nn.Linear(1024, 512), torch.nn.ReLU(), torch.nn.Linear(512, 10)).cuda()
opt = torch.optim.SGD(net.parameters(), lr=0.01)
for epoch in range(1, a.epochs + 1):
    x = torch.randn(a.batch, 1024, 1024, device="cuda")     # 每个样本 4 MB
    for _ in range(20):
        loss = torch.nn.functional.cross_entropy(net(x[:, 0]), torch.randint(0, 10, (a.batch,), device="cuda"))
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"epoch {epoch}/{a.epochs} loss {loss.item():.4f}", flush=True)
    time.sleep(1)
print("训练完成", flush=True)
