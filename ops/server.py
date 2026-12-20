"""排查用的 MCP 服务器，网关把它们当上游接入。python ops/server.py platform | logs | infra | code | experiment
experiment 是评测之后加的，评测结果里没有它。

默认查现场；设置 OPS_SNAPSHOT 就读存下来的现场，这时写操作只记录、不执行。
OPS_FAULTS 指向一个 JSON 文件时，按 {"logs": "hang"} 或 {"infra.rabbitmq_status": "error"} 让工具出故障（演练用）：
  hang 不返回   error 报错   stale 返回故障发生之前的旧数据，并声明不是最新   empty 日志是空的，而且不声明（采集坏了却没人知道）
"""
import functools
import json
import os
import re
import sys
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from sources import Live, Repo, Snapshot, SourceError

SNAPSHOT = os.environ.get("OPS_SNAPSHOT")
MAX_LINE = 400

group = sys.argv[1]
app = FastMCP(group)
source = Snapshot(SNAPSHOT) if SNAPSHOT else Live()


def fault(tool):
    try:
        faults = json.loads(Path(os.environ["OPS_FAULTS"]).read_text(encoding="utf-8"))
    except (KeyError, OSError, ValueError):
        return None
    return faults.get(f"{group}.{tool}") or faults.get(group)


def result(text, error=False, **meta):
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=error, _meta={k: v for k, v in meta.items() if v} or None)


def tool(fn, write=False):
    """注册一个工具：统一处理演练故障和取数失败。函数第一个参数是数据源。"""
    @functools.wraps(fn)
    def call(**kwargs):
        kind, src = fault(fn.__name__), source
        if kind == "hang":
            time.sleep(3600)
        if kind == "error":
            return result("连接被拒绝", error=True)
        if kind == "stale":
            src = Snapshot(Path(SNAPSHOT) / "before")
        try:
            text = "没有匹配的日志" if kind == "empty" and fn.__name__ != "list_logs" else fn(src, **kwargs)
            text, file = text if isinstance(text, tuple) else (text, None)      # 读源文件时同时返回文件名，行号就是文件里的行号
            return result(text, partial="stale" if kind == "stale" else None, file=file)
        except SourceError as e:
            return result(str(e), error=True)

    # FastMCP 从函数签名生成参数说明，去掉内部用的 src
    import inspect
    sig = inspect.signature(fn)
    call.__signature__ = sig.replace(parameters=list(sig.parameters.values())[1:], return_annotation=CallToolResult)
    call.__annotations__ = {k: v for k, v in fn.__annotations__.items() if k != "src"} | {"return": CallToolResult}
    app.add_tool(call, name=fn.__name__, description=fn.__doc__,
                 annotations=ToolAnnotations(readOnlyHint=not write, destructiveHint=write), structured_output=False)
    return fn


SPRING = re.compile(r"^\S+T(\d\d:\d\d:\d\d)\.\d+\S* +(\w+) \d+ --- \[[^]]*\] \[[^]]*\] (?:[\w$]+\.)*(\S+?) *: ")


def framework(line):
    """框架自己打的普通日志，平台启动一次就有几十行，和排查几乎没有关系。"""
    return re.match(r"^\S+T\S+ +INFO \d+ --- ", line) and " com.jobprep." not in line


def brief(line):
    """Spring 日志每行有一百来个字符的固定开头，只留下时间、级别和类名。"""
    return SPRING.sub(r"\1 \2 \3: ", line)[:MAX_LINE]


def write_tool(fn):
    return tool(fn, write=True)


def table(rows, *columns):
    """columns: 'key' 或 'key:标题'"""
    if not rows:
        return "（没有数据）"
    cols = [c.split(":") if ":" in c else (c, c) for c in columns]
    cell = lambda v: "-" if v is None else " ".join(str(v).split())
    return "\n".join([" | ".join(t for _, t in cols)] + [" | ".join(cell(r.get(k)) for k, _ in cols) for r in rows])


if group == "platform":
    TASK_COLUMNS = ("id:任务", "userName:提交人", "scriptName:脚本", "status:状态", "gpuNeed:要几张卡", "priority:优先级", "attempt:第几次执行",
                    "workerName:执行机", "createdAt:提交时间", "startedAt:开始时间", "finishedAt:结束时间")

    @tool
    def get_overview(src):
        """平台整体情况：每台执行机的卡数、是否启用、是否在线、谁在用；每个用户的显卡限额、正在用几张、几个任务在排队。"""
        (workers, at), (users, _) = src.read("workers"), src.read("users")
        return (f"查询时间 {at}\n\n执行机\n" + table(workers, "id", "name:名字", "gpuTotal:总卡数", "gpuUsed:已用", "enabled:启用", "online:在线", "running:正在用")
                + "\n\n用户\n" + table(users, "id", "name:名字", "role:角色", "maxGpu:显卡限额", "usedGpu:正在用", "waiting:排队任务数"))

    @tool
    def list_tasks(src, status: str = "", user: str = "", limit: int = 20):
        """最近的任务，新的在前。status 可填 WAITING / RUNNING / SUCCESS / FAILED / CANCELLED，user 填提交人名字，不填就是全部。"""
        rows, at = src.read("tasks")
        rows = [t for t in rows if status.upper() in ("", t["status"]) and user in ("", t["userName"])]
        return f"查询时间 {at}，最近 100 个任务里符合条件的有 {len(rows)} 个，显示前 {limit} 个\n" + table(rows[:limit], *TASK_COLUMNS)

    @tool
    def get_task(src, task_id: int):
        """一个任务的详情：参数、每次执行的退出码、失败原因、日志最后一段、实时日志。成员在网页详情页上看到的就是这些内容。"""
        d, at = src.read(f"task/{task_id}")
        t, out = d["task"], [f"查询时间 {at}"]
        out += [table([t], *TASK_COLUMNS), f"参数 {t['params']}", f"下次可以执行的时间 {t.get('nextRunAt') or '-'}"]
        for a in d["attempts"]:
            out += [f"\n第 {a['attempt']} 次执行：执行机 {a['workerName']}，{a['startedAt']} 到 {a['endedAt'] or '还没结束'}，退出码 {a['exitCode']}，"
                    f"失败原因 {a.get('failReason') or '没有记录'}（{a.get('analyzedBy') or '未分析'}），建议 {a.get('advice') or '-'}",
                    "日志最后一段：\n" + (a["logTail"] or "（空）")[-3000:]]
        return "\n".join(out) + (f"\n\n实时日志：\n{d['liveLog'][-2000:]}" if d.get("liveLog") else "")

    @tool
    def get_metrics(src, minutes: int = 15):
        """最近若干分钟的趋势，每 30 秒一行：排队数、运行数、最久等了多少秒、每分钟成功和失败数、在线执行机数、待发消息数。"""
        rows, at = src.read("metrics")
        return f"查询时间 {at}\n" + table(rows[-minutes * 6:][::3], "at:时间", "waiting:排队", "running:运行", "oldestWaitS:最久等待秒数", "success1m:一分钟成功",
                                      "failed1m:一分钟失败", "workersOnline:在线执行机", "outboxPending:待发消息")

    @tool
    def get_changes(src, limit: int = 20):
        """在平台上做过的配置变更：谁、什么时候、把什么从什么改成什么。不经过平台的改动（比如直接改服务器上的文件）不在这里。"""
        rows, at = src.read("changes")
        return f"查询时间 {at}\n" + table(rows[:limit], "createdAt:时间", "actor:操作人", "target:对象", "oldValue:原来", "newValue:改成")

    @tool
    def list_scripts(src):
        """登记的训练脚本：命令和参数范围。"""
        rows, at = src.read("scripts")
        return f"查询时间 {at}\n" + table(rows, "id", "name:名字", "description:说明", "command:命令", "params:参数")

    def write(what, path, body):
        if SNAPSHOT:
            with open(os.environ["OPS_WRITES"], "a", encoding="utf-8") as f:
                f.write(json.dumps({"path": path, "body": body}, ensure_ascii=False) + "\n")
        else:
            source.api(path, body)
        return "已执行：" + what

    @write_tool
    def set_user_quota(src, user_id: int, max_gpu: int):
        """修改一个用户的显卡限额。"""
        return write(f"用户 {user_id} 的显卡限额改为 {max_gpu}", f"/admin/users/{user_id}/max-gpu", {"value": max_gpu})

    @write_tool
    def set_worker_enabled(src, worker_id: int, enabled: bool):
        """启用或停用一台执行机。停用后它不再领新任务，正在跑的不受影响。"""
        return write(f"执行机 {worker_id} {'启用' if enabled else '停用'}", f"/admin/workers/{worker_id}/enabled", {"value": enabled})

    @write_tool
    def set_script_command(src, script_id: int, command: list[str]):
        """修改一个脚本的命令，command 是完整的命令数组。"""
        return write(f"脚本 {script_id} 的命令改为 {command}", f"/admin/scripts/{script_id}/command", {"value": command})

    @write_tool
    def retry_task(src, task_id: int):
        """把一个已经失败或取消的任务重新排队。"""
        return write(f"任务 {task_id} 重新排队", f"/tasks/{task_id}/retry", {})

    @write_tool
    def cancel_task(src, task_id: int):
        """取消一个任务。"""
        return write(f"取消任务 {task_id}", f"/tasks/{task_id}/cancel", {})

elif group == "logs":
    @tool
    def list_logs(src):
        """有哪些日志，以及大小和最后一次写入的时间。task-23-1 是任务 23 第 1 次执行的完整训练日志。"""
        rows, at = src.read("logs")
        return f"查询时间 {at}\n" + table(rows, "name:名字", "bytes:字节", "modified:最后写入", "error:问题")

    PROBLEM = re.compile(r"\b(WARN|ERROR|FATAL)\b|Error\b|Exception|Traceback|失败|拒绝|没成功|过期|停止")

    @tool
    def recent_problems(src, limit: int = 12):
        """平台和执行机日志里最近的警告和报错，内容相同、只有数字不同的合并成一行。不包含训练日志。"""
        rows, at = src.read("logs")
        found = {}
        for name in [r["name"] for r in rows if not r["name"].startswith("task-")]:
            lines = src.read(f"log/{name}")[0]["text"].splitlines()
            for i, line in enumerate(lines):
                if PROBLEM.search(line):
                    key = name, re.sub(r"\d+", "#", brief(line))
                    found[key] = found.get(key, (0,))[0] + 1, i - len(lines), line
        latest = sorted(found.items(), key=lambda x: x[1][1])[-limit:]
        return f"查询时间 {at}\n" + ("\n".join(f"{name}{f'（共 {n} 次）' if n > 1 else ''}：{brief(line)}" for (name, _), (n, _, line) in latest) or "没有警告和报错")

    @tool
    def read_log(src, name: str, contains: str = "", lines: int = 40):
        """读一份日志的最后若干行。contains 不为空时只看包含这段文字的行，不区分大小写。不填时，平台日志里框架自己的 INFO 日志会省略。"""
        d, at = src.read(f"log/{name}")
        rows = [x for x in d["text"].splitlines() if contains.lower() in x.lower()]
        kept = rows if contains else [x for x in rows if not framework(x)]
        head = (f"查询时间 {at}，日志最后写入 {d['modified']}，符合条件的共 {len(rows)} 行，"
                + (f"省略框架日志 {len(rows) - len(kept)} 行，" if len(kept) < len(rows) else "") + f"显示最后 {min(lines, len(kept))} 行\n")
        rows = kept
        return head + "\n".join(map(brief, rows[-lines:]))

elif group == "infra":
    @tool
    def check_services(src):
        """每个进程和每个依赖现在是否正常：两份平台、执行机、MySQL、Redis、RabbitMQ。"""
        rows, at = src.read("services")
        return f"查询时间 {at}\n" + table([{**r, "ok": "正常" if r["ok"] else "异常"} for r in rows], "name:名字", "ok:状态", "detail:说明")

    @tool
    def mysql_status(src):
        """MySQL 里正在进行的事务、谁在等谁的锁、连接数。"""
        d, at = src.read("mysql")
        return (f"查询时间 {at}\n\n正在进行的事务\n" + table(d["transactions"], "connection_id:连接", "state:状态", "seconds:已持续秒数", "rows_locked:锁住行数", "user:用户", "command:连接状态", "query:语句")
                + "\n\n锁等待\n" + table(d["lock_waits"], "waiting_pid:等待的连接", "wait_age_secs:等了几秒", "waiting_query:等待的语句", "blocking_pid:被谁挡住", "locked_table:表")
                + "\n\n状态\n" + table(d["status"], "Variable_name:指标", "Value:值"))

    @tool
    def rabbitmq_status(src):
        """RabbitMQ 每个队列积压多少条消息、有几个消费者。task.dead 里是处理失败多次的消息。"""
        rows, at = src.read("rabbitmq")
        return f"查询时间 {at}\n" + table(rows, "name:队列", "messages_ready:等待处理", "messages_unacknowledged:处理中", "consumers:消费者")

    @tool
    def redis_status(src):
        """Redis 的内存、连接数、淘汰的键。"""
        d, at = src.read("redis")
        return f"查询时间 {at}\n" + "\n".join(f"{k}: {v}" for k, v in d.items())

    @tool
    def gpu_status(src):
        """执行机上每张显卡的型号、驱动、显存占用、利用率。"""
        rows, at = src.read("gpu")
        return f"查询时间 {at}\n" + table(rows, *(rows[0] if rows else ()))

    @tool
    def disk_status(src):
        """磁盘空间。"""
        text, at = src.read("disk")
        return f"查询时间 {at}\n{text}"

elif group == "code":
    repo = Repo(os.environ["OPS_REPO"])

    @tool
    def list_commits(src, limit: int = 10):
        """平台和执行机代码最近的提交，新的在前，第一个就是线上正在运行的版本：提交号、时间、作者、说明、改了哪些文件。"""
        return table(repo.commits(max(1, min(limit, 30))), "commit:提交", "at:时间", "author:作者", "message:说明", "files:改动的文件")

    @tool
    def show_commit(src, commit: str):
        """一次提交具体改了什么。每行是 文件:行号 +加的 / -删的 / 没改的 内容。"""
        return repo.diff(commit)

    @tool
    def read_code(src, file: str, start: int = 1, lines: int = 80):
        """读线上版本的一个源文件，从第 start 行开始，每行前面是文件里的行号。"""
        return repo.read(file, start, max(1, min(lines, 200)))

    @tool
    def search_code(src, text: str, limit: int = 30):
        """在线上版本的源码里搜一段文字，不区分大小写。"""
        return repo.search(text, max(1, min(limit, 100)))

elif group == "experiment":
    def version(d):
        return f"{d['name']} v{d['version']}"

    def show_diff(diff, a, b):
        out = [table(diff["changes"], "part:在哪", "name:是什么", f"a:{a}", f"b:{b}")] if diff["changes"] else []
        out += [f"{c['part']} 的代码 {c['file']} 改了：\n" + "\n".join(c["lines"][:60]) for c in diff["code"]]
        return "\n".join(out) or "参数、数据、代码都一样"

    @tool
    def trace_experiment(src, task_id: int):
        """从一次训练的结果倒着查：用了哪一版数据，那一版数据每一步用了什么参数，和上一版数据比改了什么。模型效果变差、变模糊时先看这个。"""
        d, at = src.read(f"experiment/{task_id}")
        e, out = d["experiment"], [f"查询时间 {at}"]
        out += [f"任务 {task_id}：{e['task']['scriptName']}，{e['task']['status']}，参数 {e['task']['params']}，指标 {(e['result'] or {}).get('metrics') or '-'}"]
        for data, change in zip(e["data"], d["dataChanges"]):
            v, prev = change["version"], change["previous"]
            out += [f"\n{change['param']} 用的是 {version(v)}，原始数据 {data['source']}，数量 {v['counts']}，做法："]
            out += [f"  {i}. {s['name']} {json.dumps(s['params'], ensure_ascii=False)}" + (f"，{s['decision']['by']} 确认时去掉 {len(s['decision']['remove'])} 个" if s["decision"] else "")
                    for i, s in enumerate(data["steps"], 1)]
            out += [f"和上一版 {version(prev)} 比：\n" + show_diff(change["diff"], version(prev), version(v)) if prev else "这是第一个版本，没有上一版可比"]
        return "\n".join(out) + ("" if e["data"] else "\n这次训练没有用平台上的数据版本")

    @tool
    def compare_experiments(src, task_a: int, task_b: int):
        """对比两次训练：指标差多少（带 @ 的是分组指标，比如 psnr@150m 是 150 米的图），参数、数据、代码哪里不一样。"""
        d, at = src.read(f"comparison/{task_a}-{task_b}")
        a, b = (json.loads((d[k]["result"] or {}).get("metrics") or "{}") for k in "ab")
        rows = [{"name": n, "a": a.get(n), "b": b.get(n), "d": round(b[n] - a[n], 3) if n in a and n in b else None} for n in sorted(a.keys() | b.keys())]
        names = f"任务 {task_a}", f"任务 {task_b}"
        return f"查询时间 {at}\n指标\n" + table(rows, "name:指标", f"a:{names[0]}", f"b:{names[1]}", "d:变化") + "\n\n哪里不一样\n" + show_diff(d["diff"], *names)

if __name__ == "__main__":
    app.run()
