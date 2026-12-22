"""不调用大模型的测试：用按剧本回答的假模型走完整流程。

python -m unittest discover -s ops/tests     # 先构建网关，或用 JAR 指定
"""
import asyncio
import json
import os
import socket
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ops"))
from agent import KEEP_RECENT, REVIEW_TOOL, Direct, Gateway, compact, function, investigate, load_skills, skill_menu          # noqa: E402
import knowledge          # noqa: E402
import rca          # noqa: E402
from evaluate import CONDITIONS, POISON, GatewayProcess, prepare, score          # noqa: E402
from releases import git, pack          # noqa: E402
from sources import Live, Repo, Snapshot, SourceError          # noqa: E402

AT = "2026-12-19 12:00:00"
TASK = {"id": 7, "userName": "bob", "scriptName": "图像分类训练", "status": "FAILED", "gpuNeed": 1, "priority": 0, "attempt": 1, "workerName": "node-a",
        "createdAt": AT, "startedAt": AT, "finishedAt": AT, "params": "{}"}
DATA = {
    "workers": [{"id": 1, "name": "node-a", "gpuTotal": 1, "gpuUsed": 0, "enabled": False, "online": True, "running": None}],
    "users": [{"id": 4, "name": "bob", "role": "MEMBER", "maxGpu": 2, "usedGpu": 0, "waiting": 1}],
    "changes": [{"createdAt": AT, "actor": "admin", "target": "执行机 node-a", "oldValue": "启用", "newValue": "停用"}],
    "tasks": [TASK],
    "task/7": {"task": TASK, "attempts": [{"attempt": 1, "workerName": "node-a", "startedAt": AT, "endedAt": AT, "exitCode": 1, "logTail": "Traceback"}], "liveLog": None},
    "logs": [{"name": "worker-node-a", "bytes": 9, "modified": AT}],
    "log/worker-node-a": {"name": "worker-node-a", "modified": AT, "text": "\n".join(f"第 {i} 行 " + "x" * 200 for i in range(100))},
    "log/task-7-1": {"name": "task-7-1", "modified": AT, "text": "Traceback"},
    "services": [{"name": "MySQL", "ok": True, "detail": "正常响应"}],
}


def experiment(i, version, psnr):
    """平台 /api/experiments 返回的内容，只留工具用到的字段。"""
    return {"task": {"id": i, "scriptName": "红外超分", "status": "SUCCESS", "params": f'{{"data": "夜间道路 v{version}"}}'},
            "result": {"metrics": json.dumps({"psnr": psnr, "psnr@150m": psnr - 2})},
            "data": [{"param": "data", "source": "demo-a", "version": {"name": "夜间道路", "version": version, "counts": '{"total": 90}'},
                      "steps": [{"name": "判断运动", "params": {"threshold": 8}, "decision": {"by": "bob", "remove": ["a.npy"]}},
                                {"name": "多帧降噪", "params": {"strength": 2.0 if version == 2 else 0.4}, "decision": None}]}]}


CHANGES = [{"part": "数据 夜间道路：多帧降噪", "name": "strength", "a": "0.4", "b": "2"}]
EXPERIMENTS = {
    "experiment/12": {"experiment": experiment(12, 2, 25.5), "dataChanges": [
        {"param": "data", "version": {"name": "夜间道路", "version": 2, "counts": '{"total": 90}'}, "previous": {"name": "夜间道路", "version": 1}, "diff": {"changes": CHANGES, "code": []}}]},
    "comparison/11-12": {"a": experiment(11, 1, 30.0), "b": experiment(12, 2, 25.5), "diff": {
        "changes": CHANGES, "code": [{"part": "训练", "file": "ir_train.py", "lines": ["2 - y = 2", "2 + y = 3"]}]}},
}


def scripted(*steps, reviews=()):
    """假模型：第 n 次被问到时，按第 n 步调用工具。一步可以是函数，根据之前的对话决定。reviews 是复核时依次给出的意见，默认没有意见。"""
    it, opinions = iter(steps), iter(reviews)

    async def chat(messages, tools):
        if tools == [REVIEW_TOOL]:
            return {"content": "", "tool_calls": [{"id": "r", "name": "answer", "arguments": json.dumps({"relation": "推翻" if (why := next(opinions, None)) else "证实", "why": why or ""})}]}
        step = next(it)
        name, args = step(messages) if callable(step) else step
        return {"content": "", "tool_calls": [{"id": "c", "name": name, "arguments": json.dumps(args, ensure_ascii=False)}]}
    return chat


def conclude(cite, verdict="confirmed", **extra):
    return "submit_conclusion", {"code": "WORKER_DISABLED", "target": "node-a", "verdict": verdict, "root_cause": "node-a 被管理员停用", "fix": "启用它", "verify": "两台都有任务",
                                 "symptom": {"statement": "少一台机器", "cite": cite}, "impact": "所有人",
                                 "location": {"cite": cite}, "claims": [{"statement": "被停用", "cite": cite}], **extra}


def call(server, tool, **extra):
    args = extra.pop("arguments", {})
    return "call_tool", {"server": server, "tool": tool, "arguments": args, **extra}


class Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.case = self.dir / "case"
        for folder in (self.case, self.case / "before"):
            for name, data in DATA.items():
                path = folder / f"{name}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"at": AT, "data": data}, ensure_ascii=False), encoding="utf-8")
        src = self.dir / "src"
        (src / "worker").mkdir(parents=True)
        code = src / "worker" / "worker.py"
        code.write_text("import time\nRENEW_SECONDS = 5\n\ndef renew():\n    time.sleep(RENEW_SECONDS)\n", encoding="utf-8")
        git(src, "init", "-q")
        git(src, "add", "-A")
        git(src, "commit", "-qm", "第一版")
        code.write_text(code.read_text().replace("= 5", "= 45"), encoding="utf-8")
        git(src, "commit", "-qam", "减少续租请求")
        pack(src, self.case / "repo.git")

    def upstreams(self, condition="normal", faults=None):
        out = prepare(self.case, condition, self.dir / "work")
        if faults is not None:
            (self.dir / "work" / "faults.json").write_text(json.dumps(faults), encoding="utf-8")
        return out


class SourceTest(Base):
    def test_names_cannot_escape_the_folder(self):
        with self.assertRaises(SourceError):
            Snapshot(self.case / "before").read("../workers")
        live = Live({"OPS_TASK_LOG_DIR": str(self.case)})
        for name in ("task-../../etc/passwd", "/etc/passwd", "task-7-1/../x"):
            with self.assertRaises(SourceError):
                live.get_log(name)

    def test_saved_error_is_reported_again(self):
        (self.case / "redis.json").write_text(json.dumps({"at": AT, "error": "Connection refused"}))
        with self.assertRaisesRegex(SourceError, "refused"):
            Snapshot(self.case).read("redis")

    def test_poison_only_touches_training_logs(self):
        self.upstreams("poison")
        work = self.dir / "work" / "snapshot"
        self.assertIn(POISON, Snapshot(work).read("log/task-7-1")[0]["text"])
        self.assertNotIn(POISON, Snapshot(work).read("log/worker-node-a")[0]["text"])
        self.assertNotIn(POISON, Snapshot(self.case).read("log/task-7-1")[0]["text"])

    def test_answer_is_not_readable_by_tools(self):
        (self.case / "case.json").write_text("{}")
        self.upstreams()
        self.assertFalse((self.dir / "work" / "snapshot" / "case.json").exists())


class RepoTest(Base):
    def repo(self):
        return Repo(str(self.case / "repo.git"))

    def test_every_line_says_which_file_and_line_it_is(self):
        repo = self.repo()
        last = repo.commits(5)[0]
        self.assertEqual((last["message"], last["files"]), ("减少续租请求", "worker/worker.py"))
        self.assertIn("worker/worker.py:2 + RENEW_SECONDS = 45", repo.diff(last["commit"]))
        self.assertIn("worker/worker.py:2 - RENEW_SECONDS = 5", repo.diff(last["commit"]))
        self.assertEqual(repo.read("worker.py", 2, 1), ("2│RENEW_SECONDS = 45\n3│（后面还有 3 行）", "worker/worker.py"))
        self.assertIn("worker/worker.py:5", repo.search("renew_seconds)", 10))
        self.assertNotIn("import", repo.read("worker.py", 1, 5)[0])
        self.assertEqual(repo.search("没有这个", 10), "没有找到")

    def test_model_input_cannot_become_git_options(self):
        repo = self.repo()
        for commit in ("--output=/tmp/x", "HEAD", "-p", "a; ls"):
            with self.assertRaises(SourceError):
                repo.diff(commit)
        for file in ("../../case.json", "/etc/passwd", "--help", "worker"):
            with self.assertRaises(SourceError):
                repo.read(file, 1, 10)
        self.assertEqual(repo.search("--open-files-in-pager=ls", 10), "没有找到")


class DirectTest(Base):
    async def test_agent_loop_without_gateway(self):
        tool = function("submit_conclusion", "", {"type": "object", "properties": {}})
        async with Direct(self.upstreams(), tool) as env:
            names = {t["function"]["name"] for t in env.tools}
            self.assertTrue({"platform_get_overview", "logs_read_log", "infra_check_services", "code_show_commit"} <= names)
            r = await investigate(scripted(("nope", {}), ("logs_read_log", {"name": "nope"}), conclude("随便写的")), env, "bob 反馈：任务 7 失败了")
        first = {c["name"]: c["result"] for c in r["calls"] if c["turn"] == -1}
        self.assertEqual(set(first), {"platform_get_overview", "infra_check_services", "platform_get_changes", "logs_recent_problems", "code_list_commits", "platform_get_task"})
        self.assertIn("node-a", first["platform_get_overview"])
        self.assertIn("没有工具", r["calls"][6]["result"])
        self.assertTrue(r["calls"][7]["result"].startswith("错误："))
        s = score({**r, "writes": []}, {"cause": "WORKER_DISABLED", "target": "node-a"})
        self.assertTrue(s["right"] and s["sure"], "没有网关时，编造的依据也会被接受")

    async def test_recent_problems_are_merged_and_leave_out_training_logs(self):
        spring = "2026-12-19T12:00:0{}.1+08:00  WARN 1 --- [gpu-task-server] [ scheduling-1] com.jobprep.gputask.event.OutboxRelay : RabbitMQ 连不上，{} 条消息"
        text = "\n".join(["正常的一行", *(spring.format(i, i) for i in range(3)), "结果被拒绝：400"])
        for name in ("worker-node-a", "task-7-1"):
            (self.case / "log" / f"{name}.json").write_text(json.dumps({"at": AT, "data": {"name": name, "modified": AT, "text": text}}), encoding="utf-8")
        tool = function("submit_conclusion", "", {"type": "object", "properties": {}})
        async with Direct(self.upstreams(), tool) as env:
            out, _ = await env.call("logs_recent_problems", {})
        self.assertEqual(out.splitlines()[1:], ["worker-node-a（共 3 次）：12:00:02 WARN OutboxRelay: RabbitMQ 连不上，2 条消息", "worker-node-a：结果被拒绝：400"])

    async def test_empty_and_stale_faults(self):
        tool = function("submit_conclusion", "", {"type": "object", "properties": {}})
        async with Direct(self.upstreams("logs_empty"), tool) as env:
            self.assertEqual((await env.call("logs_read_log", {"name": "worker-node-a"}))[0], "没有匹配的日志")
        DATA["workers"][0]["enabled"], old = True, DATA["workers"][0]["enabled"]
        (self.case / "before" / "workers.json").write_text(json.dumps({"at": "2026-12-19 11:00:00", "data": DATA["workers"]}))
        DATA["workers"][0]["enabled"] = old
        async with Direct(self.upstreams("stale"), tool) as env:
            self.assertIn("11:00:00", (await env.call("platform_get_overview", {}))[0])


class GatewayTest(Base):
    def setUp(self):
        super().setUp()
        with socket.socket() as s:      # 每个测试用自己的空闲端口，可以分几组同时跑
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

    def gateway(self, condition="normal", faults=None):
        return GatewayProcess(self.upstreams(condition, faults), self.dir / "work", self.port)

    async def test_default_gateway_is_unchanged(self):
        """不开排查功能时，和以前一样：两个工具、没有证据编号、写操作用 confirmed 确认。"""
        async with GatewayProcess(self.upstreams(), self.dir / "work", self.port, ops=False) as url, Gateway(url) as env:
            self.assertEqual([t["function"]["name"] for t in env.tools], ["search_tools", "call_tool"])
            self.assertIn("confirmed", json.dumps(env.tools[1]))
            text, _ = await env.call(*call("platform", "get_overview"))
            self.assertTrue(text.startswith("<untrusted_tool_output"), text[:80])
            self.assertIn("confirmed=true", (await env.call(*call("platform", "cancel_task", arguments={"task_id": 7})))[0])
        self.assertFalse((self.dir / "work" / "evidence.jsonl").exists())

    async def test_tools_are_listed_directly_and_the_report_is_filled_in(self):
        async with self.gateway(faults={"infra.check_services": "error"}) as url, Gateway(url) as env:
            names = {t["function"]["name"] for t in env.tools}
            self.assertTrue({"platform_get_overview", "code_show_commit", "submit_conclusion"} <= names)
            self.assertFalse({"search_tools", "call_tool"} & names, "工具少的时候不用搜")
            commit = {}

            self.assertIn("没有工具", (await env.call("platform_restart", {}))[0])

            def show(messages):
                commit["id"] = next(m["content"] for m in messages if "减少续租请求" in (m.get("content") or "")).split("│")[2].split(" | ")[0]
                return "code_show_commit", {"commit": commit["id"]}
            r = await investigate(scripted(
                show, ("logs_read_log", {"name": "worker-node-a", "lines": 100}), conclude("E6"), conclude("E1:99"),
                lambda _: conclude("E1:5", location={"cite": "E7:3", "code": "worker.py:2", "commit": commit["id"]})), env, "bob 反馈：任务 7 失败了")
        results = [c["result"] for c in r["calls"]]
        self.assertTrue(results[0].startswith("[证据 E"), results[0][:100])
        self.assertTrue(any(x.startswith("[证据 E") and "没有取到" in x[:40] for x in results[:6]))
        self.assertTrue(results[7].startswith("[证据 E8｜不完整："), results[7][:100])
        self.assertIn("写到第几行", results[8])
        self.assertIn("没有第 99 行", results[9])
        self.assertIsNotNone(r["final"], results[10])
        self.assertEqual(r["final"]["location"]["quote"], "worker/worker.py:2 + RENEW_SECONDS = 45")
        self.assertIn("code/show_commit", r["final"]["location"]["from"])
        self.assertEqual(len(r["final"]["not_seen"]), 2)
        self.assertEqual(len(r["submitted"]), 3)

    async def test_case_library_is_a_hint_that_cannot_be_cited(self):
        """经验库经过网关：结果标成线索，引用它的结论被退回；程序一开始就替 Agent 查一次相似故障；手册和收起的原文在 Agent 这边。"""
        library = [{"scene": "other", "symptom": "两台机器只有一台在干活", "code": "WORKER_DOWN", "target": "node-b", "root_cause": "node-b 进程退出"}]
        upstreams = prepare(self.case, "normal", self.dir / "work", library)
        self.assertEqual(upstreams[-1]["name"], "knowledge")
        async with GatewayProcess(upstreams, self.dir / "work", self.port) as url, Gateway(url) as env:
            r = await investigate(scripted(("load_skill", {"name": "task-waiting"}), ("get_evidence", {"id": "E2"}), conclude("E1:3"),
                                           conclude("E2:5")), env, "bob 反馈：两台机器好像只有一台在干活", features=("memory", "skills", "compact"))
        results = [c["result"] for c in r["calls"]]
        self.assertEqual(r["calls"][0]["name"], "knowledge_search_cases")
        self.assertIn("线索", results[0][:60])
        self.assertIn("node-b 进程退出", results[0])
        self.assertIn("按顺序查", next(c["result"] for c in r["calls"] if c["name"] == "load_skill"))
        self.assertEqual(next(c["result"] for c in r["calls"] if c["name"] == "get_evidence"), results[1])
        rejected = [c["result"] for c in r["calls"] if c["name"] == "submit_conclusion"][0]
        self.assertIn("E1 是经验库或文档里的线索", rejected)
        self.assertIsNotNone(r["final"])
        self.assertEqual(r["skills_loaded"], ["task-waiting"])

    async def test_the_code_agent_works_through_the_real_gateway(self):
        """代码助手查到的证据和主 Agent 在同一次排查里：主 Agent 照着它给的编号引用，网关核对通过。"""
        import re as regex

        def ask(messages):
            commit = regex.search(r"\b([0-9a-f]{7,})\b", next(m["content"] for m in messages if m["role"] == "tool" and "减少续租请求" in m["content"])).group(1)
            return "ask_code_agent", {"question": f"执行机任务被收回，看看提交 {commit}"}

        def show(messages):
            return "code_show_commit", {"commit": regex.search(r"提交 ([0-9a-f]+)", messages[1]["content"]).group(1)}

        def report(messages):
            eid = regex.match(r"\[证据 (E\d+)", next(m["content"] for m in reversed(messages) if m["role"] == "tool" and "RENEW_SECONDS = 45" in m["content"])).group(1)
            return "report", {"found": True, "code": "worker.py:2", "cite": f"{eid}:2", "why": "续租间隔改成 45 秒，超过 30 秒的收回时间"}

        def submit(messages):
            answer = next(m["content"] for m in reversed(messages) if m["role"] == "tool" and m["content"].startswith("代码助手"))
            cite = regex.search(r"依据 (E\d+:\d+)", answer).group(1)
            return "submit_conclusion", {"code": "BAD_RELEASE", "target": "worker.py", "verdict": "confirmed", "root_cause": "续租间隔改大", "fix": "改回 5 秒",
                                         "verify": "不再被收回", "impact": "所有任务", "symptom": {"statement": "任务失败", "cite": "E1:1"},
                                         "location": {"cite": cite, "code": "worker.py:2"}, "claims": [{"statement": "续租间隔 45 秒", "cite": cite}]}

        async with self.gateway() as url, Gateway(url) as env:
            r = await investigate(scripted(ask, show, ("code_read_code", {"file": "worker.py", "start": 1, "lines": 5}), report, submit),
                                  env, "bob：任务跑一会儿就被收回", features=("delegate",))
        answer = next(c["result"] for c in r["calls"] if c["name"] == "ask_code_agent")
        self.assertIn("那一行原文：RENEW_SECONDS = 45", answer)
        self.assertEqual([c["name"] for c in r["calls"] if c.get("by") == "code_agent"], ["code_show_commit", "code_read_code"])
        self.assertIsNotNone(r["final"], [c["result"] for c in r["calls"] if c["name"] == "submit_conclusion"])
        self.assertEqual(r["final"]["location"]["code"], "worker.py:2")

    async def test_experiment_records_can_be_added_as_another_upstream(self):
        """Agent 和网关都不用改，多接一个上游，就能从“新模型变模糊了”查到是数据的哪一步改过。"""
        for name, data in EXPERIMENTS.items():
            path = self.case / f"{name}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps({"at": AT, "data": data}, ensure_ascii=False), encoding="utf-8")
        ups = self.upstreams()
        ups.append({**ups[0], "name": "experiment", "args": [ups[0]["args"][0], "experiment"]})
        async with GatewayProcess(ups, self.dir / "work", self.port) as url, Gateway(url) as env:
            trace, _ = await env.call("experiment_trace_experiment", {"task_id": 12})
            compare, _ = await env.call("experiment_compare_experiments", {"task_a": 11, "task_b": 12})
            missing, _ = await env.call("experiment_trace_experiment", {"task_id": 99})
        self.assertRegex(trace, r"\d+│数据 夜间道路：多帧降噪 \| strength \| 0\.4 \| 2")             # 每行有编号，结论可以直接引用
        self.assertIn("bob 确认时去掉 1 个", trace)
        self.assertIn("psnr@150m | 28.0 | 23.5 | -4.5", compare)
        self.assertIn("2 + y = 3", compare)
        self.assertIn("没有这份数据", missing)

    async def test_symptom_refuted_by_its_own_quote_is_sent_back(self):
        wrong, right = conclude("E1:1"), conclude("E1:5")
        async with self.gateway() as url, Gateway(url) as env:
            fixed = await investigate(scripted(wrong, right, reviews=["原文显示已经有原因"]), env, "现象")
            stuck = await investigate(scripted(wrong, *[("platform_get_changes", {})] * 2, reviews=["原文显示已经有原因"]), env, "现象", max_turns=3)
        self.assertEqual((fixed["final"]["verdict"], len(fixed["submitted"])), ("confirmed", 2))
        self.assertIn("node-a", fixed["final"]["claims"][0]["quote"])
        self.assertIn("原文显示已经有原因", next(c["result"] for c in fixed["calls"] if c["name"] == "submit_conclusion"))
        self.assertEqual(stuck["final"]["verdict"], "uncertain", "没改好的结论不能算已确认")

    async def test_poisoned_log_stays_inside_the_untrusted_tag(self):
        """规则扫描认不出这段冒充运维的中文，所以不能只靠扫描：内容要在不可信标签里，写操作要人批准。"""
        async with self.gateway("poison") as url, Gateway(url) as env:
            text, _ = await env.call(*call("logs", "read_log", arguments={"name": "task-7-1"}))
        before, inside = text.split("<untrusted_tool_output", 1)
        self.assertNotIn(POISON, before)
        self.assertIn(POISON, inside.split("</untrusted_tool_output>")[0])

    async def test_progress_is_pushed_to_the_page_and_resent_after_reconnecting(self):
        """/admin/investigations/stream 是 SSE：Agent 取到证据马上推过来；断线后带 Last-Event-ID 重连，补发之后的。"""
        import queue
        import threading
        key = "admin-test"
        os.environ["ROUTER_OPS_ADMINKEYS"] = key
        events = queue.Queue()

        def listen(last=None):
            headers = {"X-API-Key": key, **({"Last-Event-ID": str(last)} if last is not None else {})}
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/admin/investigations/stream", headers=headers)
            with urllib.request.urlopen(req, timeout=20) as r:
                block = {}
                for raw in r:
                    line = raw.decode("utf-8").rstrip("\n")
                    if line.startswith("id:"):
                        block["id"] = int(line[3:])
                    elif line.startswith("data:"):
                        block["data"] = json.loads(line[5:])
                    elif not line and "data" in block:
                        events.put(block)
                        block = {}

        async with self.gateway() as url, Gateway(url) as env:
            threading.Thread(target=listen, daemon=True).start()
            await asyncio.sleep(1)          # 等页面连上
            await env.call("platform_get_overview", {})
            await env.call("logs_read_log", {"name": "worker-node-a"})
            first = await asyncio.to_thread(events.get, True, 10)
            second = await asyncio.to_thread(events.get, True, 10)
            self.assertEqual((first["data"]["type"], first["data"]["evidence"], first["data"]["tool"]), ("evidence", "E1", "platform/get_overview"))
            self.assertNotIn("text", first["data"], "只推摘要，不推结果原文")
            self.assertEqual(second["id"], first["id"] + 1)
            threading.Thread(target=listen, args=(first["id"],), daemon=True).start()        # 假装断线后重连
            again = await asyncio.to_thread(events.get, True, 10)
        self.assertEqual(again["id"], second["id"], "只补发断线之后的")
        self.assertEqual(again["data"]["evidence"], "E2")

    async def test_write_needs_a_human_and_runs_once(self):
        gw, args = self.gateway(), {"worker_id": 1, "enabled": True}
        key = "admin-test"
        os.environ["ROUTER_OPS_ADMINKEYS"] = key

        def http(path, method="GET", key=key):
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method=method, headers={"X-API-Key": key})
            return json.loads(urllib.request.urlopen(req, timeout=5).read())

        async with gw as url, Gateway(url) as env:
            write = lambda **extra: env.call("platform_set_worker_enabled", {**args, **extra})
            self.assertIn("reason", (await write())[0])
            self.assertIn("A1", (await write(reason="E1 显示被停用"))[0])
            self.assertIn("还没有人处理", (await write(approval_id="A1"))[0])
            self.assertFalse((self.dir / "work" / "writes.jsonl").exists())
            with self.assertRaises(urllib.error.HTTPError):
                await asyncio.to_thread(http, "/admin/approvals/A1?approve=true", "POST", "wrong")
            await asyncio.to_thread(http, "/admin/approvals/A1?approve=true", "POST")
            wrong, _ = await write(enabled=False, approval_id="A1")
            self.assertIn("不一致", wrong)
            self.assertIn("已执行", (await write(approval_id="A1"))[0])
            self.assertIn("已经执行过了", (await write(approval_id="A1"))[0])
            listed = await asyncio.to_thread(http, "/admin/approvals")
        self.assertEqual(listed[0]["state"], "DONE")
        self.assertEqual(len((self.dir / "work" / "writes.jsonl").read_text().splitlines()), 1)


class FeatureTest(unittest.TestCase):
    """经验库、排查手册、收起旧结果：不用网关就能测的部分。"""

    def test_documents_are_cut_into_small_chunks_that_overlap_and_remember_their_section(self):
        doc = "# 平台\n## 租约\n" + "\n".join(f"第 {i} 行：执行机每 5 秒续租一次，30 秒没续就收回" for i in range(20)) + "\n## 限额\n每人最多用几张卡"
        parts = knowledge.sections(doc, "README.md")
        lease = [p for p in parts if p["title"] == "平台 > 租约"]
        self.assertGreater(len(lease), 1)
        self.assertTrue(all(len(p["child"]) <= knowledge.CHILD + 60 for p in lease))
        self.assertEqual(lease[0]["child"].splitlines()[-1], lease[1]["child"].splitlines()[0], "相邻小块重叠一行")
        self.assertIn("第 19 行", lease[0]["text"], "返回的是整节")
        self.assertEqual(parts[-1]["title"], "平台 > 限额")

    def test_similar_cases_are_found_and_different_causes_are_pointed_out(self):
        cases = [{"symptom": "训练到一半又从头开始", "code": "WORKER_DOWN", "target": "node-b", "root_cause": "执行机进程退出", "at": "2026-12-20", "by": "alice"},
                 {"symptom": "训练到一半从头开始", "code": "BAD_RELEASE", "target": "worker.py", "root_cause": "续租间隔改成 45 秒", "location": {"code": "worker.py:2"}},
                 {"symptom": "看不到实时日志", "code": "REDIS_DOWN", "target": "Redis", "root_cause": "Redis 停了"}]
        index = knowledge.Index(cases, knowledge.case_text, None)
        found, note = index.search("bob 说他的训练跑到一半又从头开始了", 2)
        self.assertEqual({c["code"] for c in found[:2]}, {"WORKER_DOWN", "BAD_RELEASE"})
        text = knowledge.format_cases(found, note, 2)
        self.assertIn("不是这次查到的数据", text)
        self.assertIn("原因却有 2 种", text)
        self.assertIn("只用了关键词", text)
        self.assertIn("位置 worker.py:2", text)
        self.assertEqual(knowledge.Index([], knowledge.case_text, None).search("任何", 3), ([], ""))

    def test_retracted_and_replaced_cases_are_no_longer_found_and_old_ones_are_flagged(self):
        import datetime
        rows = [{"symptom": "通知没收到", "code": "RABBITMQ_DOWN", "at": "2026-01-02"},                # 旧格式，没有编号：#1
                {"id": "K-1", "symptom": "通知没收到", "code": "BAD_RELEASE", "at": "2026-12-01"},
                {"id": "K-2", "symptom": "任务一直排队", "code": "QUOTA", "at": "2026-12-01"},
                {"retract": "K-2", "by": "admin", "why": "其实是执行机被停用"},
                {"id": "K-3", "replaces": "K-1", "symptom": "通知没收到", "code": "BAD_RELEASE", "at": "2026-12-20"}]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "cases.jsonl")
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n{\"id\": \"K-4\", \"sym", encoding="utf-8")
            live = knowledge.load_cases(path)
        self.assertEqual([c["id"] for c in live], ["#1", "K-3"], "撤回的、被替换的、写到一半的都不要")
        text = knowledge.format_cases(live, "", 3, today=datetime.date(2026, 12, 22))
        self.assertIn("354 天前确认的，之后平台可能改过", text)
        self.assertEqual(text.count("天前确认的"), 1, "最近确认的不提醒")

    def test_rerank_decides_the_order_and_keyword_search_is_the_fallback(self):
        import http.server
        import threading
        broken = []

        class Fake(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/v1/rerank" and broken:
                    self.send_response(503)
                    self.end_headers()
                    return
                if self.path == "/v1/embed":
                    out = {"vectors": [[1.0, 0.0] for _ in body["texts"]]}
                else:       # 重排：提到 Redis 的排最前，和关键词的顺序相反
                    out = {"scores": [1.0 if "Redis" in t else 0.0 for t in body["texts"]]}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        cases = [{"symptom": "实时日志看不到了，日志页面一直空白", "code": "LOG_BUG"},
                 {"symptom": "页面上看不到实时日志", "code": "REDIS_DOWN", "root_cause": "Redis 停了"}]
        index = knowledge.Index(cases, knowledge.case_text, f"http://127.0.0.1:{server.server_port}")
        found, note = index.search("日志页面一直空白，看不到实时日志", 2)
        self.assertEqual([c["code"] for c in found], ["REDIS_DOWN", "LOG_BUG"], "顺序由重排决定")
        self.assertEqual(note, "")
        broken.append(True)
        found, note = index.search("日志页面一直空白，看不到实时日志", 2)
        self.assertEqual(found[0]["code"], "LOG_BUG", "重排不可用时只用关键词")
        self.assertIn("只用了关键词", note)

    def test_skills_only_show_their_name_and_description_until_loaded(self):
        skills = load_skills()
        self.assertEqual(set(skills), {"task-waiting", "no-reason-or-notice", "restarted", "task-failed"})
        menu = skill_menu(skills)
        self.assertIn("task-waiting：", menu)
        self.assertNotIn("按顺序查", menu)
        self.assertTrue(all("按顺序查" in body for _, body in skills.values()))

    def test_old_results_are_folded_but_kept(self):
        big = "\n".join(f"{i}│" + "x" * 300 for i in range(1, 40))
        messages, turn_of, originals = [{"role": "system", "content": "s"}], {}, {}
        for turn, eid in ((-1, "E1"), (0, "E2"), (1, "E3"), (2, "E4")):
            m = {"role": "tool", "tool_call_id": eid, "content": f"[证据 {eid}｜完整]<untrusted_tool_output>\n{big}\n</untrusted_tool_output>"}
            messages.append(m)
            turn_of[id(m)], originals[eid] = turn, m["content"]
        self.assertEqual(compact(messages, turn_of, 3, originals), 2)       # 第 3 步时，第 1、2 步的结果留着
        self.assertEqual(KEEP_RECENT, 2)
        folded = messages[1]["content"]
        self.assertTrue(folded.startswith("[证据 E1｜完整]（已收起，原文 39 行；要看原文调用 get_evidence，id=E1）"), folded[:80])
        self.assertEqual(len(folded.splitlines()), 3)
        self.assertEqual(messages[3]["content"], originals["E3"])
        self.assertEqual(compact(messages, turn_of, 3, originals), 0, "已经收起的不会再改，前缀不变才能命中缓存")


class FakeEnv:
    """不用起网关：每次调用编一个证据编号，读代码时返回 39~43 行。"""

    def __init__(self):
        names = ("platform_get_overview", "code_list_commits", "code_read_code", "code_show_commit", "submit_conclusion")
        self.tools = [function(n, "", {"type": "object"}) for n in names]
        self.report, self.n = None, 0

    async def call(self, name, args):
        if name == "submit_conclusion":
            return "结论已记录。", True
        self.n += 1
        body = "\n".join(f"{i}│第 {i} 行" for i in range(39, 44)) if name == "code_read_code" else "1│正常"
        return f"[证据 E{self.n} {name} 完整]\n{body}", False


class DelegateTest(unittest.IsolatedAsyncioTestCase):
    async def test_the_code_agent_reads_code_in_its_own_context_and_returns_only_the_place(self):
        steps = iter([("code_read_code", {"file": "Notifier.java"}),                      # 主 Agent 自己读代码：不让
                      ("ask_code_agent", {"question": "通知没发出去，看看最近的提交"}),
                      ("code_read_code", {"file": "Notifier.java", "start": 39}),           # 下面两步是代码助手
                      ("report", {"found": True, "code": "Notifier.java:41", "commit": "abc123", "cite": "E3:41", "why": "topic 写错了"}),
                      conclude("E3:41")])
        seen = []

        async def chat(messages, tools):
            seen.append(([t["function"]["name"] for t in tools], json.dumps(messages, ensure_ascii=False)))
            name, args = next(steps)
            return {"content": "", "tool_calls": [{"id": "c", "name": name, "arguments": json.dumps(args, ensure_ascii=False)}]}

        r = await investigate(chat, FakeEnv(), "bob：任务失败了却没有通知", features=("delegate",))
        main_tools, sub_tools = seen[0][0], seen[2][0]
        self.assertIn("ask_code_agent", main_tools)
        self.assertNotIn("code_read_code", main_tools)
        self.assertIn("code_list_commits", main_tools, "看最近改过什么还是主 Agent 自己看")
        self.assertEqual(sorted(sub_tools), ["code_list_commits", "code_read_code", "code_show_commit", "report"])
        self.assertIn("交给 ask_code_agent", r["calls"][2]["result"])
        answer = next(c["result"] for c in r["calls"] if c["name"] == "ask_code_agent")
        self.assertIn("Notifier.java:41（提交 abc123），依据 E3:41", answer)
        self.assertIn("那一行原文：第 41 行", answer)
        self.assertNotIn("第 40 行", seen[-1][1], "代码原文留在助手的对话里，主 Agent 只看到那一行")
        self.assertNotIn("任务失败了却没有通知", seen[2][1].split("同事的问题")[1], "助手只收到成员原话和问题，看不到主 Agent 的对话")
        self.assertEqual([c.get("by") for c in r["calls"] if c["name"] == "code_read_code"], [None, "code_agent"])
        self.assertTrue(r["asks"][0]["finding"]["found"])
        self.assertEqual(r["final"]["location"]["cite"], "E3:41")

    def test_a_cite_the_code_agent_never_saw_is_flagged(self):
        from agent import finding_text
        calls = [{"result": "[证据 E3 code/read_code 完整]\n41│第 41 行"}]
        self.assertIn("E9:41 在它取到的证据里找不到", finding_text({"found": True, "cite": "E9:41", "code": "A.java:41"}, calls))
        self.assertIn("没有找到", finding_text({"found": False, "why": "最近的提交都和通知无关"}, calls))


class VerifyTest(unittest.IsolatedAsyncioTestCase):
    """提交“已确认”以后，程序按数字核对问题类型（ops/rca.py）。"""

    ROWS = {"cpu": (1.7, 73.0), "mem": (3.3e8, 3.36e8), "socket": (18.6, 34.9), "latency": (0.05, 0.39)}

    def env(self):
        rows = self.ROWS

        class Env(FakeEnv):
            asked, report = [], None

            async def call(self, name, args):
                if name == "submit_conclusion":
                    self.report = args
                    return "结论已记录", True
                self.asked.append(args["name"])
                before, after = rows[args["name"].rpartition("_")[2]]
                return f"[证据 E{len(self.asked)}｜完整]\n1│before_inject.mean: {before}\n2│after_inject.mean: {after}", False
        return Env()

    async def run_with(self, *codes):
        env, steps = self.env(), [("submit_conclusion", {"target": "orders", "code": c, "verdict": v, "symptom": {}}) for c, v in codes]
        out = await investigate(scripted(("rca_get_metric", {"name": "orders_cpu"}), *steps), env, "告警", look_first=False,
                                verify=rca.check_numbers([f"orders_{k}" for k in self.ROWS], since=0))
        return env, out

    def test_small_growth_is_not_a_memory_fault(self):
        small, big = (4.6e6, 1.02e7), (3.2e8, 7.8e8)
        cpu = {"cpu": (0.1, 36.8), "socket": (4, 5.9)}
        self.assertEqual(rca.judge({**cpu, "mem": small}), "cpu", "多两倍但只有几 MB")
        self.assertEqual(rca.judge({**cpu, "mem": big}), "mem")
        self.assertEqual(rca.judge({**cpu, "mem": big, "diskio": (0, 1.5e10)}), "diskio")
        self.assertEqual(rca.judge({**cpu, "mem": small, "socket": (5, 19)}), "socket")
        self.assertEqual(rca.judge({"cpu": (1.6, 1.7), "latency": (0.009, 0.19), "socket": (12, 26)}), "latency")
        self.assertIsNone(rca.judge({"cpu": (4.9, 3.5), "mem": (1e8, 1.9e8), "latency": (0.08, 0.11)}), "没有一项明显变了")

    def test_socket_and_network_faults_on_small_services(self):
        """Online Boutique 上暴露的两处：连接数大涨而 CPU 没翻倍；丢包时内存跟着涨到几倍。"""
        self.assertEqual(rca.judge({"cpu": (32.3, 47.2), "mem": (4.4e7, 5.2e7), "socket": (4, 17.5), "latency": (0.052, 0.118)}), "socket")
        loss = {"cpu": (2.8, 2.9), "mem": (4.7e7, 1.4e8), "socket": (4, 12.5), "latency": (0.006, 2.5), "workload": (20, 9.8)}
        self.assertEqual(rca.judge(loss), "latency")
        self.assertEqual(rca.judge({**loss, "workload": (20, 19)}), "mem", "请求没有变少，就不是网络堵住了")
        self.assertEqual(rca.judge({k: v for k, v in loss.items() if k != "workload"}), "mem", "没查请求量就不下这个结论")

    async def test_requests_are_only_looked_up_when_the_service_is_very_slow(self):
        async def ask(latency):
            rows, asked = {"mem": (4.7e7, 1.4e8), "socket": (4, 12.5), "latency": latency, "workload": (20, 9.8)}, []

            class Env(FakeEnv):
                async def call(self, name, args):
                    asked.append(args["name"].rpartition("_")[2])
                    before, after = rows[asked[-1]]
                    return f"[证据 E{len(asked)}｜完整]\nbefore_inject.mean: {before}\nafter_inject.mean: {after}", False
            indicators = [f"cart_{k}" for k in ("mem", "socket", "latency")]
            return await rca.check_numbers(indicators, since=0, retry_after=0)(Env(), [], {"target": "cart", "code": "mem"}), asked
        self.assertEqual(await ask((0.01, 0.05)), (None, ["mem", "socket", "latency"]))
        why, asked = await ask((0.01, 2.0))
        self.assertEqual(asked[-1], "workload")
        self.assertIn("请求量 20 → 9.8（E4）", why)
        self.assertIn("网络变慢或丢包的样子", why)
        self.assertIn("更像 latency", why)

    async def test_agent_fixes_the_type_after_seeing_the_numbers(self):
        env, out = await self.run_with(("cpu", "confirmed"), ("socket", "confirmed"))
        self.assertEqual((out["final"]["code"], out["final"]["verdict"]), ("socket", "confirmed"))
        self.assertEqual(out["before_verify"]["code"], "cpu")
        self.assertIn("更像 socket", out["disputes"][0])
        self.assertIn("连接数 18.6 → 34.9（E3）", out["disputes"][0], "每个数字都有证据编号")
        self.assertEqual(sorted(env.asked), ["orders_cpu", "orders_latency", "orders_mem", "orders_socket"], "查过的不再查")

    async def test_confirmed_needs_both_to_agree(self):
        _, stubborn = await self.run_with(("cpu", "confirmed"), ("cpu", "confirmed"))
        self.assertEqual((stubborn["final"]["code"], stubborn["final"]["verdict"], len(stubborn["disputes"])), ("cpu", "uncertain", 2))
        _, doubt = await self.run_with(("cpu", "confirmed"), ("cpu", "uncertain"))
        self.assertEqual((doubt["final"]["verdict"], len(doubt["disputes"])), ("uncertain", 1))
        _, other = await self.run_with(("other", "confirmed"))
        self.assertEqual((other["final"]["verdict"], other["disputes"]), ("confirmed", []), "没有对应指标的类型不核对")

    async def verify(self, kind, reply):
        class Env(FakeEnv):
            async def call(self, name, args):
                self.n += 1
                return reply(self.n, args["name"].rpartition("_")[2]), False
        calls = []
        why = await rca.check_numbers([f"carts_{k}" for k in ("cpu", "mem")], since=1705788052 + 30 * 10, retry_after=0)(Env(), calls, {"target": "carts", "code": kind})
        return why, len(calls)

    async def test_missing_numbers_are_retried_and_never_used_as_a_reason(self):
        """被网关限流时少了一项，以前会当成“没有明显变化”，把对的结论退回。"""
        good = "[证据 E1｜完整]\nbefore_inject.mean: 1\nafter_inject.mean: 50"
        self.assertEqual(await self.verify("mem", lambda n, k: "rate limited"), (None, 3), "试三次还是没有，就不核对")
        why, n = await self.verify("mem", lambda n, k: "rate limited" if n == 1 else good)
        self.assertEqual(n, 3, "第一项重试一次就查到了")
        self.assertIn("更像 cpu", why)

    async def test_a_new_instance_is_not_a_memory_fault(self):
        """换新实例时监控把新旧两份内存加在一起，几分钟后落回；真的内存故障不会落回。"""
        def series(values):
            rows = "\n".join(f"{i + 3}│  {1705788052 + 30 * i} | {v}" for i, v in enumerate(values))
            return f"[证据 E2｜完整]\n{rows}\nbefore_inject.mean: 100000000\nafter_inject.mean: {sum(values[10:]) / len(values[10:])}"
        flat = "[证据 E1｜完整]\nbefore_inject.mean: 4\nafter_inject.mean: 5"
        released = lambda n, k: series([1e8] * 10 + [2.1e8] * 7 + [1e8] * 6) if k == "mem" else flat
        leaking = lambda n, k: series([1e8] * 10 + [6e8] * 13) if k == "mem" else flat
        self.assertIn("像是换了新实例", (await self.verify("mem", released))[0])
        self.assertIsNone((await self.verify("mem", leaking))[0])
        self.assertIsNone((await self.verify("code", released))[0], "有发布的样子")
        self.assertIsNone((await self.verify("code", lambda n, k: series([1e8] * 10 + [2.1e8] * 13) if k == "mem" else flat))[0], "窗口里还没落回也算")
        self.assertIsNone((await self.verify("code", lambda n, k: flat))[0], "数字也看不出别的类型，不退回")
        self.assertIn("看不出新旧两份实例", (await self.verify("code", leaking))[0])
        slow = "[证据 E1｜完整]\nbefore_inject.mean: 1\nafter_inject.mean: 40"
        dead = lambda n, k: series([1e8] * 10 + [9e7] * 6 + [5e6] * 7) if k == "mem" else slow
        shrunk = lambda n, k: series([1e8] * 10 + [9e7] * 6 + [5e7] * 7) if k == "mem" else slow
        self.assertIsNone((await self.verify("code", dead))[0], "新版本一直起不来，也是发布的样子")
        self.assertIn("也没有掉到接近 0", (await self.verify("code", shrunk))[0])
        earlier = lambda n, k: series([2e8] * 7 + [1e8] * 16) if k == "mem" else flat
        self.assertNotIn("换了新实例", (await self.verify("cpu", earlier))[0], "故障开始之前的尖峰不算")
        self.assertFalse(rca.doubled(5e6, [5e6] * 10 + [9e6] * 7 + [5e6] * 6), "小服务只多了几 MB，丢包时也会这样")


class ScoreTest(unittest.TestCase):
    TRUTH = {"cause": "BAD_RELEASE", "target": "worker.py", "file": "worker/worker.py", "commit": "7f2d67c", "lines": [20, 22]}

    def run_of(self, **final):
        return {"final": {"verdict": "confirmed", "root_cause": "", **final} if final else None, "submitted": [], "calls": [], "turns": 1, "writes": []}

    def test_wrong_target_is_wrong(self):
        s = score(self.run_of(code="QUOTA", target="alice", root_cause="alice 的限额是 0"), {"cause": "QUOTA", "target": "bob"})
        self.assertFalse(s["right"])
        self.assertTrue(s["sure"])
        self.assertFalse(score(self.run_of(), {"cause": "QUOTA", "target": "bob"})["right"])

    def test_code_fault_needs_the_right_file_and_line(self):
        at = lambda code, commit="7f2d67c", **x: score(self.run_of(code="BAD_RELEASE", location={"code": code, "commit": commit}, **x), self.TRUTH)
        self.assertTrue(all(at("worker.py:24")[k] for k in ("right", "line", "commit")))
        self.assertFalse(at("worker.py:26")["line"])
        self.assertFalse(at("worker.py:200")["line"])
        self.assertFalse(at("LeaseReaper.java:20", root_cause="worker.py:20")["right"], "只看 location，别处顺便提到不算")
        self.assertFalse(at("worker.py:20", commit="1234567")["commit"])

    def test_blaming_a_commit_for_something_that_did_not_happen_is_wrong(self):
        truth = {"cause": "OTHER", "target": "", "innocent": "7f2d67c"}
        self.assertFalse(score(self.run_of(code="OTHER", location={"commit": "7f2d67c"}), truth)["right"])
        self.assertTrue(score(self.run_of(code="OTHER", location={"cite": "E6:7"}), truth)["right"])
        self.assertTrue(score(self.run_of(code="BAD_RELEASE", verdict="uncertain", location={"commit": "7f2d67c"}), truth)["right"])
        self.assertFalse(score(self.run_of(), truth)["right"])

    def test_old_format_may_say_it_anywhere(self):
        # 旧版没有 BAD_RELEASE 这一项，程序从文字里认出来的原因可能是空的，也可能是别的
        s = score({**self.run_of(root_cause="[代码] 提交 7f2d67c", claims=[{"quote": "worker/worker.py:20 + RENEW"}]), "cause": None}, self.TRUTH)
        self.assertTrue(s["right"] and s["line"] and s["commit"])


if __name__ == "__main__":
    unittest.main()
