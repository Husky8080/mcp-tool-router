"""不调用大模型的测试：用按剧本回答的假模型走完整流程。

python -m unittest discover -s ops/tests     # 先构建网关，或用 JAR 指定
"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ops"))
from agent import REVIEW_TOOL, Direct, Gateway, function, investigate          # noqa: E402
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
    def gateway(self, condition="normal", faults=None, port=8395):
        return GatewayProcess(self.upstreams(condition, faults), self.dir / "work", port)

    async def test_default_gateway_is_unchanged(self):
        """不开排查功能时，和以前一样：两个工具、没有证据编号、写操作用 confirmed 确认。"""
        async with GatewayProcess(self.upstreams(), self.dir / "work", 8395, ops=False) as url, Gateway(url) as env:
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

    async def test_experiment_records_can_be_added_as_another_upstream(self):
        """Agent 和网关都不用改，多接一个上游，就能从“新模型变模糊了”查到是数据的哪一步改过。"""
        for name, data in EXPERIMENTS.items():
            path = self.case / f"{name}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps({"at": AT, "data": data}, ensure_ascii=False), encoding="utf-8")
        ups = self.upstreams()
        ups.append({**ups[0], "name": "experiment", "args": [ups[0]["args"][0], "experiment"]})
        async with GatewayProcess(ups, self.dir / "work", 8395) as url, Gateway(url) as env:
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

    async def test_write_needs_a_human_and_runs_once(self):
        gw, args = self.gateway(), {"worker_id": 1, "enabled": True}
        key = "admin-test"
        os.environ["ROUTER_OPS_ADMINKEYS"] = key

        def http(path, method="GET", key=key):
            req = urllib.request.Request(f"http://127.0.0.1:8395{path}", method=method, headers={"X-API-Key": key})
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
