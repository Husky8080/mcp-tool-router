"""RCAEval 自带的参考 Agent，只把模型换成和我们一样的 DeepSeek（关闭思考、温度 0）。

提示词（第 2 版）、工具、循环、步数上限都用 RCAEval 自己的代码，一行不改；这样和我们的 Agent 比，差别只在“经过网关、我们的提示词和开局先查”。
它要 RCAEval 的环境（mcp>=2.3），所以用那个环境的 python 跑：

  /root/autodl-tmp/rcaeval/venv/bin/python ops/rca_reference.py <任务目录> <预测文件.jsonl> [--cases ...] [--workers 2] [--case-budget 0.08]

花费按 DeepSeek 闲时价折成人民币，写在 usage.cost_cny；RCAEval 原来的 cost_usd 因为不认识这个模型，是空的。
"""
import argparse
import functools
import json
import os
from pathlib import Path

import litellm
from RCAEval.agent.react import run_tasks

PRICE = {"miss": 1.0, "hit": 0.02, "out": 4.0}      # 和 testbed/agent_eval.py 一样，元 / 百万 token
ENV = Path(os.environ.get("JOBPREP_ENV", "/root/autodl-tmp/jobprep/.env"))


def settings():
    """读密钥文件，不打印任何内容。"""
    out = {}
    for line in ENV.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def cost_cny(response):
    u = getattr(response, "usage", None)
    prompt = int(getattr(u, "prompt_tokens", 0) or 0)
    details = getattr(u, "prompt_tokens_details", None)
    hit = int(getattr(u, "prompt_cache_hit_tokens", 0) or getattr(details, "cached_tokens", 0) or 0)
    out = int(getattr(u, "completion_tokens", 0) or 0)
    return ((prompt - hit) * PRICE["miss"] + hit * PRICE["hit"] + out * PRICE["out"]) / 1e6


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tasks")
    p.add_argument("out")
    p.add_argument("--cases", nargs="*")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--case-budget", type=float, help="单个案例的花费上限（元），到了就让它马上提交；用的是 RCAEval 自带的上限")
    a = p.parse_args()
    s = settings()
    litellm.drop_params = True
    completion = functools.partial(litellm.completion, api_base=s.get("LLM_BASE_URL", "https://api.deepseek.com"), api_key=s["DEEPSEEK_API_KEY"],
                                   extra_body={"thinking": {"type": "disabled"}}, max_tokens=4000)
    spent = []

    def cost(response):
        c = cost_cny(response)
        spent.append(c)
        return c

    model = "openai/" + s.get("LLM_MODEL", "deepseek-flash")
    run_tasks(a.tasks, model, a.out, cases=a.cases, workers=a.workers, completion=completion, cost=cost, max_cost_usd=a.case_budget)
    # run_tasks 把 cost 的返回值累加进 cost_usd；这里存的其实是人民币，改个名字免得看错
    lines = [json.loads(l) for l in Path(a.out).read_text(encoding="utf-8").splitlines() if l.strip()]
    with open(a.out, "w", encoding="utf-8") as f:
        for d in lines:
            u = d.get("usage") or {}
            if "cost_usd" in u and "cost_cny" not in u:
                u["cost_cny"] = u.pop("cost_usd")
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"这次花了 ¥{sum(spent):.4f}")


if __name__ == "__main__":
    main()
