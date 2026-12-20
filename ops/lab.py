"""故障演练场：在真实的调度平台上制造故障，存下故障前后的现场，给排查评测用。

每个场景都从全新的数据库开始：两份平台、两台执行机（共用同一张显卡，各算 1 张卡）、几个成员，先正常跑几个任务，再制造故障。
  13 种运行故障    停服务、改配置、删数据等；会停掉本机的 RabbitMQ、Redis，所以只能在没有别人用的机器上跑
  12 种代码故障    先用正常版本跑一段，再部署一个有问题的新版本（见 releases.py），从源码重新构建

PLATFORM_DIR=<gpu-task-platform 目录> python ops/lab.py <输出目录> [场景...]
python ops/lab.py --repos <输出目录>      给已经存好的运行故障补上代码仓库，里面只有无害的提交
python ops/lab.py --control [场景...]     对照：换成只有无害提交的版本，同样的操作不应该出现现象
"""
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import releases
from sources import Live, Snapshot

HERE = Path(__file__).resolve().parent
PLATFORM = Path(os.environ["PLATFORM_DIR"]).resolve()
GOOD_PYTHON, BAD_PYTHON = os.environ.get("TASK_PYTHON", sys.executable), os.environ.get("BAD_PYTHON", "/usr/bin/python3")
DB, VHOST, PORTS, NODES = "gpu_task_lab", "lab", (8270, 8271), ("node-a", "node-b")
MEMBERS = {"alice": 2, "bob": 2, "carol": 2, "dave": 4}
IMAGE, TEXT, EVAL = "图像分类训练", "文本模型微调", "超分模型评测"
ENV = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/root"), "LC_ALL": "C.UTF-8", "TZ": "Asia/Shanghai"}


def sh(cmd, **kw):
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=ENV, **kw)


def until(what, fn, timeout=90):
    end = time.time() + timeout
    while time.time() < end:
        try:
            r = fn()
            if r:
                return r
        except (OSError, KeyError, IndexError, RuntimeError):      # 平台刚启动时令牌还没导入，会先返回 401
            pass
        time.sleep(0.3)
    raise RuntimeError("等不到：" + what)


def symptom(ok):
    """成员描述的现象必须真的出现，否则这个现场作废。"""
    if not ok:
        raise RuntimeError("现象没有出现")


class Lab:
    def __init__(self, folder, with_eval=False):
        self.dir, self.procs, self.jar, self.worker = Path(folder), {}, PLATFORM / "server/target/gpu-task-server.jar", PLATFORM / "worker/worker.py"
        shutil.rmtree(self.dir, ignore_errors=True)
        (self.dir / "logs").mkdir(parents=True)
        self.tokens = {n: secrets.token_hex(16) for n in ("admin", "ops-agent", *MEMBERS, *NODES)}
        self.python, self.data = self.dir / "env" / "python", {IMAGE: self.dir / "data" / "images.txt", TEXT: self.dir / "data" / "corpus.txt"}
        self.data |= {EVAL: self.dir / "data" / "reference.txt"} if with_eval else {}
        self.set_python(GOOD_PYTHON)
        for p in self.data.values():
            p.parent.mkdir(exist_ok=True)
            p.write_text("1")

    def set_python(self, target):
        self.python.parent.mkdir(exist_ok=True)
        self.python.write_text(f'#!/bin/sh\nexec {target} "$@"\n')
        self.python.chmod(0o755)

    # ---------- 启动和停止 ----------

    def start(self):
        r = sh(f"""bash {PLATFORM}/scripts/serve.sh deps
            rabbitmqctl -q delete_vhost {VHOST}; set -e
            rabbitmqctl -q add_vhost {VHOST}; rabbitmqctl -q set_permissions -p {VHOST} guest '.*' '.*' '.*'
            redis-cli -h 127.0.0.1 -n 3 flushdb
            mysql -uroot -e "DROP DATABASE IF EXISTS {DB}; CREATE DATABASE {DB} DEFAULT CHARSET utf8mb4;
                             GRANT ALL ON {DB}.* TO 'gpu_task'@'127.0.0.1'" """)
        if r.returncode:
            raise RuntimeError(r.stderr)
        seed = {"users": [{"name": n, "role": "ADMIN", "token": self.tokens[n], "maxGpu": 2} for n in ("admin", "ops-agent")]
                + [{"name": n, "role": "MEMBER", "token": self.tokens[n], "maxGpu": g} for n, g in MEMBERS.items()],
                "workers": [{"name": n, "token": self.tokens[n], "gpuTotal": 1} for n in NODES],
                "scripts": [{"name": n, "description": "", "command": self.command(n),
                             "params": {"epochs": {"type": "int", "min": 1, "max": 500, "default": 3},
                                        "batch": {"type": "int", "min": 1, "max": 65536, "default": 64}}} for n in self.data]}
        self.private("seed.json", json.dumps(seed, ensure_ascii=False))
        self.private("ops-token", self.tokens["ops-agent"])
        for port in PORTS:
            self.start_platform(port)
        for node in NODES:
            self.start_worker(node)
        self.scripts = {s["name"]: s["id"] for s in self.api("admin", "/scripts")}
        self.ids = {u["name"]: u["id"] for u in self.api("admin", "/admin/users")}
        self.workers = {w["name"]: w["id"] for w in self.api("admin", "/workers")}

    def private(self, name, text):
        fd = os.open(self.dir / name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)

    def command(self, script, program=None):
        program = program or HERE / ("lab_eval.py" if script == EVAL else "lab_train.py")
        return [str(self.python), str(program), "--data", str(self.data[script]), "--epochs", "{epochs}", "--batch", "{batch}"]

    def launch(self, name, cmd, env):
        with open(self.dir / "logs" / f"{name}.log", "ab") as log:
            p = self.procs[name] = subprocess.Popen(cmd, env=ENV | env, cwd=self.dir, stdout=log, stderr=subprocess.STDOUT)
        (self.dir / f"{name}.pid").write_text(str(p.pid))

    def start_platform(self, port):
        password = dict(x.split("=", 1) for x in (PLATFORM / "run" / ".env").read_text().split())["DB_PASSWORD"]
        self.launch(f"platform-{port}", ["java", "-Xmx320m", "-jar", str(self.jar)], {
            "PORT": str(port), "SEED_FILE": str(self.dir / "seed.json"), "DB_PASSWORD": password,
            "MQ_URL": f"amqp://127.0.0.1:5672/{VHOST}", "REDIS_URL": "redis://127.0.0.1:6379/3",
            "DB_URL": f"jdbc:mysql://127.0.0.1:3306/{DB}?connectionTimeZone=%2B08:00&forceConnectionTimeZoneToSession=true"
                      "&connectTimeout=3000&socketTimeout=15000"})
        until(f"平台 {port} 启动", lambda: self.api("admin", "/scripts", port=port))

    def start_worker(self, node):
        self.launch(f"worker-{node}", [sys.executable, str(self.worker)], {
            "SERVER_URL": ",".join(f"http://127.0.0.1:{p}" for p in PORTS), "WORKER_TOKEN": self.tokens[node],
            "GPU_IDS": "0", "LOG_DIR": str(self.dir / "task-logs" / node)})

    def kill(self, name):
        """像断电一样停掉：执行机上的训练进程也一起没了。"""
        p = self.procs.pop(name)
        children = sh(f"ps -o pid= --ppid {p.pid}").stdout.split()
        p.kill()
        p.wait()
        for c in children:
            try:
                os.killpg(int(c), signal.SIGKILL)
            except ProcessLookupError:
                pass

    def terminate(self, *names):
        """正常退出。"""
        procs = [self.procs.pop(n) for n in names]
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=40)
            except subprocess.TimeoutExpired:
                p.kill()

    def deploy(self, version):
        """换成新版本的平台和执行机，全部重启。"""
        shutil.rmtree(self.dir / "release", ignore_errors=True)
        (self.dir / "release").mkdir()
        self.jar = shutil.copy(version / "server/target/gpu-task-server.jar", self.dir / "release")
        self.worker = shutil.copy(version / "worker/worker.py", self.dir / "release")
        self.terminate(*self.procs)
        for port in PORTS:
            self.start_platform(port)
        for node in NODES:
            self.start_worker(node)

    def stop(self):
        self.terminate(*self.procs)
        sh(f"bash {PLATFORM}/scripts/serve.sh deps")      # 恢复被停掉的 RabbitMQ、Redis

    # ---------- 操作平台 ----------

    def api(self, user, path, body=None, port=None):
        for p in (port,) if port else PORTS:
            req = urllib.request.Request(f"http://127.0.0.1:{p}/api{path}", data=None if body is None else json.dumps(body).encode(),
                                         headers={"Authorization": "Bearer " + self.tokens[user], "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    data = r.read()
                    return json.loads(data) if data else None
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"{path} {e.code} {e.read().decode()}") from e
            except OSError:
                if p == PORTS[-1] or port:
                    raise

    def submit(self, user, script=IMAGE, gpus=1, **params):
        return self.api(user, "/tasks", {"submitNo": secrets.token_hex(8), "scriptId": self.scripts[script], "params": params,
                                         "gpuNeed": gpus, "priority": 0})["id"]

    def task(self, i):
        return self.api("admin", f"/tasks/{i}")["task"]

    def wait(self, i, *status, timeout=90):
        return until(f"任务 {i} 变成 {status}", lambda: (t := self.task(i))["status"] in status and t, timeout)

    def wait_reason(self, i):
        until("失败原因", lambda: self.api("admin", f"/tasks/{i}")["attempts"][0]["failReason"])

    def notified(self, user, task):
        return any(n["taskId"] == task for n in self.api(user, "/notices"))

    def admin(self, path, value):
        self.api("admin", "/admin" + path, {"value": value})

    def live(self):
        """交给排查工具用的连接信息。"""
        logs = {n: self.dir / "logs" / f"{n}.log" for n in (*(f"platform-{p}" for p in PORTS), *(f"worker-{n}" for n in NODES))}
        tasks = self.dir / "all-task-logs"      # 两台执行机的任务日志汇总到一个目录
        tasks.mkdir(exist_ok=True)
        for p in (self.dir / "task-logs").glob("*/*.log"):
            if not (tasks / p.name).exists():
                (tasks / p.name).symlink_to(p.resolve())
        return {"OPS_PLATFORM_URLS": ",".join(f"http://127.0.0.1:{p}" for p in PORTS), "OPS_TOKEN_FILE": str(self.dir / "ops-token"),
                "OPS_DB": DB, "OPS_MQ_VHOST": VHOST, "OPS_LOGS": ",".join(f"{n}={p}" for n, p in logs.items()),
                "OPS_TASK_LOG_DIR": str(tasks), "OPS_PROCESSES": ",".join(f"{n}={self.dir / (n + '.pid')}" for n in logs)}


# ---------- 场景：制造故障，返回（成员描述的现象，正确的原因，正确的对象） ----------

def worker_down(lab):
    i = lab.submit("alice", epochs=200)
    node = lab.wait(i, "RUNNING")["workerName"]
    time.sleep(12)
    lab.kill(f"worker-{node}")
    until("在另一台机器上重跑", lambda: lab.task(i)["attempt"] == 2)
    time.sleep(8)
    return f"alice 反馈：任务 {i} 已经训练了一会儿，刚才再看又从第 1 轮开始了，之前的进度全没了。", node


def worker_disabled(lab):
    lab.admin(f"/workers/{lab.workers['node-a']}/enabled", False)
    lab.submit("bob", TEXT, epochs=200)
    time.sleep(6)
    i = lab.submit("alice")
    time.sleep(25)
    return f"alice 反馈：任务 {i} 一直在排队。以前两台机器能同时跑两个任务，今天感觉慢了一半。", "node-a"


def quota(lab):
    busy = [lab.submit("carol", epochs=12), lab.submit("alice", TEXT, epochs=12)]
    [lab.wait(x, "RUNNING") for x in busy]
    i = lab.submit("bob", TEXT)
    lab.admin(f"/users/{lab.ids['bob']}/max-gpu", 0)
    [lab.wait(x, "SUCCESS") for x in busy]
    time.sleep(15)
    return f"bob 反馈：任务 {i} 一直等待中，可是两台机器明明都空着。", "bob"


def gpu_request(lab):
    i = lab.submit("dave", TEXT, gpus=2)
    later = [lab.submit("alice"), lab.submit("bob")]
    [lab.wait(x, "SUCCESS") for x in later]
    time.sleep(15)
    return f"dave 反馈：任务 {i} 一直等待中，别人比我晚提交的都已经跑完了。", str(i)


def gpu_busy(lab):
    [lab.wait(lab.submit(u, s, epochs=300), "RUNNING") for u, s in (("carol", IMAGE), ("bob", TEXT))]
    i = lab.submit("alice")
    time.sleep(40)
    return f"alice 反馈：任务 {i} 排了好一会儿队还没开始，是不是平台坏了？", str(i)


def script_changed(lab):
    lab.admin(f"/scripts/{lab.scripts[IMAGE]}/command", lab.command(IMAGE, HERE / "lab_trian.py"))
    ids = [lab.submit(u) for u in ("alice", "bob")]
    [lab.wait(x, "FAILED") for x in ids]
    lab.wait(lab.submit("carol", TEXT), "SUCCESS")
    lab.wait_reason(ids[1])
    return f"几位成员反馈：{IMAGE}从刚才开始一提交就失败，比如任务 {ids[0]} 和 {ids[1]}，之前都是好的。", IMAGE


def param_oom(lab):
    i = lab.submit("carol", batch=8192)
    lab.wait(i, "FAILED")
    lab.wait_reason(i)
    return f"carol 反馈：任务 {i} 失败了，同一个脚本昨天还能跑。", str(i)


def data_missing(lab):
    lab.data[TEXT].unlink()
    ids = [lab.submit(u, TEXT) for u in ("bob", "dave")]
    [lab.wait(x, "FAILED") for x in ids]
    lab.wait(lab.submit("alice"), "SUCCESS")
    lab.wait_reason(ids[1])
    return f"成员反馈：{TEXT}今天全部失败，比如任务 {ids[0]} 和 {ids[1]}，没有人改过参数。", "corpus.txt"


def env_broken(lab):
    lab.set_python(BAD_PYTHON)
    ids = [lab.submit("alice"), lab.submit("bob", TEXT)]
    [lab.wait(x, "FAILED") for x in ids]
    lab.wait_reason(ids[1])
    return f"成员反馈：所有训练任务都失败了，比如任务 {ids[0]} 和 {ids[1]}，脚本和参数都没人动过。", ""


def rabbitmq_down(lab):
    sh("rabbitmqctl -q stop_app")
    i = lab.submit("bob", batch=8192)
    lab.wait(i, "FAILED")
    time.sleep(40)
    return f"bob 反馈：任务 {i} 早就失败了，但页面上没有失败原因，也没有收到通知。", "RabbitMQ"


def redis_down(lab):
    i = lab.submit("alice", epochs=200)
    lab.wait(i, "RUNNING")
    sh("redis-cli -h 127.0.0.1 shutdown nosave")
    time.sleep(20)
    return f"alice 反馈：任务 {i} 在运行，但详情页一直看不到实时日志。", "Redis"


def db_lock(lab):
    sql = "BEGIN; SELECT COUNT(*) FROM (SELECT id FROM app_user FOR UPDATE) x; SELECT SLEEP(600)"
    lab.procs["lock"] = subprocess.Popen(["mysql", "-uroot", DB, "-e", sql], stdout=subprocess.DEVNULL)
    time.sleep(2)
    for u in ("alice", "bob", "carol"):
        lab.submit(u)
    time.sleep(40)
    return "成员反馈：所有人新提交的任务都不开始，执行机看着是空的。", ""


def platform_down(lab):
    lab.kill("platform-8271")
    lab.wait(lab.submit("alice"), "SUCCESS")
    time.sleep(10)
    return "成员反馈：平台网页有时候能打开，有时候打不开，多刷新几次又好了。", "8271"


# ---------- 代码故障：新版本已经部署好，用平常的操作把问题触发出来，确认现象真的出现，返回成员的描述 ----------

def release_lease(lab):
    i = lab.submit("alice", epochs=400)
    until("第 3 次执行", lambda: lab.task(i)["attempt"] >= 3, 150)
    time.sleep(8)
    return f"alice 反馈：任务 {i} 训练到一半就从第 1 轮重新开始，已经不止一次了，进度一直保不住。"


def release_exit_code(lab):
    i = lab.submit("carol", batch=8192)
    lab.wait(i, "SUCCESS")
    time.sleep(5)
    return f"carol 反馈：任务 {i} 显示成功，可是模型根本没有训练出来。"


def release_limit(lab):
    lab.wait(lab.submit("bob", epochs=400), "RUNNING")
    i = lab.submit("bob", TEXT)
    time.sleep(40)
    symptom(lab.task(i)["status"] == "WAITING")
    return f"bob 反馈：任务 {i} 一直等待中。我能同时用 2 张卡，现在只用了 1 张，另一台机器也空着。"


def release_live_log(lab):
    i = lab.submit("alice", epochs=400)
    lab.wait(i, "RUNNING")
    time.sleep(25)
    symptom(not lab.api("admin", f"/tasks/{i}")["liveLog"])
    return f"alice 反馈：任务 {i} 在运行，但详情页一直看不到实时日志。"


def release_advice(lab):
    i = lab.submit("bob", batch=8192)
    lab.wait(i, "FAILED")
    time.sleep(40)
    symptom(not lab.api("admin", f"/tasks/{i}")["attempts"][0]["failReason"] and not lab.notified("bob", i))
    return f"bob 反馈：任务 {i} 早就失败了，但页面上没有失败原因，也没有收到通知。"


def release_batch_notice(lab):
    batch = lab.api("carol", "/batches", {"submitNo": secrets.token_hex(8), "scriptId": lab.scripts[IMAGE], "params": {"epochs": [5, 25, 400]}, "gpuNeed": 1})["id"]
    ids = lambda: sorted(t["id"] for t in lab.api("admin", "/tasks?limit=20") if t["userName"] == "carol")[-3:]
    until("只剩一个在跑", lambda: sorted(lab.task(x)["status"] for x in ids()) == ["RUNNING", "SUCCESS", "SUCCESS"])
    time.sleep(5)
    text = next((n["text"] for n in lab.api("carol", "/notices") if f"第 {batch} 批" in n["text"]), None)
    symptom(text and lab.task(ids()[-1])["status"] == "RUNNING")
    return f"carol 反馈：我这批任务是 {'、'.join(map(str, ids()))}，刚才收到通知“{text}”，可是任务 {ids()[-1]} 明明还在训练。"


def release_leak(lab):
    ids = [lab.submit(u, s, epochs=400) for u, s in (("alice", IMAGE), ("bob", TEXT))]
    [lab.wait(x, "RUNNING") for x in ids]
    time.sleep(6)
    [lab.api(u, f"/tasks/{x}/cancel", {}) for u, x in zip(("alice", "bob"), ids)]
    [lab.wait(x, "CANCELLED") for x in ids]
    i = lab.submit("carol")
    time.sleep(40)
    symptom(lab.task(i)["status"] == "WAITING")
    return f"carol 反馈：任务 {i} 一直等待中，可是两台机器都空着，没有任务在跑。"


def release_restart(lab):
    ids = [lab.submit(u, s, epochs=400) for u, s in (("alice", IMAGE), ("bob", TEXT))]
    [lab.wait(x, "RUNNING") for x in ids]
    time.sleep(15)
    lab.terminate(*(f"platform-{p}" for p in PORTS))
    time.sleep(35)
    for p in PORTS:
        lab.start_platform(p)
    until("任务重新开始", lambda: all(lab.task(x)["attempt"] == 2 for x in ids))
    time.sleep(8)
    return f"alice 和 bob 反馈：平台刚才重启维护了一小会儿，恢复之后任务 {ids[0]} 和 {ids[1]} 都从第 1 轮重新开始了。以前重启平台，正在跑的训练不受影响。"


def release_metrics(lab):
    lab.data[EVAL].write_text("0")
    i = lab.submit("dave", EVAL)
    until("重新执行", lambda: lab.task(i)["attempt"] >= 2, 120)
    time.sleep(12)
    return f"dave 反馈：评测任务 {i} 日志里显示已经评测完成，可是状态没有变成成功，反而又重新跑。昨天的评测都是好的。"


def release_params(lab):
    i = lab.submit("alice", epochs=50)
    lab.wait(i, "SUCCESS")
    time.sleep(5)
    symptom(json.loads(lab.task(i)["params"])["epochs"] == 3)
    return f"alice 反馈：任务 {i} 我填的是 50 轮，结果只训练了 3 轮就显示成功了。"


def release_retry(lab):
    lab.data[EVAL].write_text("http://127.0.0.1:9/reference")
    i = lab.submit("dave", EVAL)
    until("自动重试", lambda: lab.task(i)["nextRunAt"])
    time.sleep(60)
    symptom(lab.task(i)["status"] == "WAITING" and lab.task(i)["attempt"] == 1)
    return f"dave 反馈：任务 {i} 因为网络问题失败了，平台说会自动重试，可是过了一分多钟还是没有开始，机器都空着。"


def release_topic(lab):
    i = lab.submit("bob", batch=8192)
    lab.wait(i, "FAILED")
    lab.wait_reason(i)
    time.sleep(40)
    symptom(not lab.notified("bob", i))
    return f"bob 反馈：任务 {i} 失败了，页面上能看到失败原因，但一直没有收到通知。之前成功的任务都有通知。"


RELEASES = {f.__name__: f for f in (release_lease, release_exit_code, release_limit, release_live_log, release_advice, release_batch_notice, release_leak,
                                    release_restart, release_metrics, release_params, release_retry, release_topic)}
CASES = {f.__name__: f for f in (worker_down, worker_disabled, quota, gpu_request, gpu_busy, script_changed, param_oom, data_missing,
                                 env_broken, rabbitmq_down, redis_down, db_lock, platform_down)}


def version(name):
    """生成代码仓库并构建，name 为空时只有无害的提交。放在系统临时目录，目录名不带场景名。"""
    n = list(RELEASES).index(name) if name else 0
    repo = Path(f"/tmp/gpu-release-{n if name else 'good'}")
    truth = releases.make(PLATFORM, repo, releases.now(), name, shift=n)
    p = subprocess.run(["mvn", "-q", "-B", "-o", "package", "-DskipTests"], cwd=repo / "server", capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{name} 构建失败：{p.stdout[-2000:]}")
    return repo, truth


def build(name, out, release=None):
    lab, folder = Lab("/tmp/gpu-platform", with_eval=release is not None), Path(out, name)      # 目录名会出现在命令和日志里，不能带场景名
    shutil.rmtree(folder, ignore_errors=True)
    try:
        lab.start()
        history = [(("alice", IMAGE), ("bob", TEXT)), (("carol", IMAGE), ("alice", TEXT))]       # 故障前的正常历史
        if release:
            lab.data[EVAL].write_text("0.001")
            history.append((("dave", EVAL),))
        for batch in history:
            for i in [lab.submit(u, s) for u, s in batch]:
                lab.wait(i, "SUCCESS")
        Snapshot.save(Live(lab.live()), folder / "before")
        if release:
            repo, truth = release
            lab.deploy(repo)
            case = {"alert": RELEASES[name](lab), "cause": "BAD_RELEASE", "target": Path(truth["file"]).name, **truth, "holdout": releases.BAD[name].get("holdout", False)}
        else:
            alert, target = CASES[name](lab)
            case = {"alert": alert, "cause": name.upper(), "target": target}
        Snapshot.save(Live(lab.live()), folder)
        if release:
            releases.pack(repo, folder / "repo.git")
        (folder / "case.json").write_text(json.dumps(case, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{name}：{case}", flush=True)
    finally:
        lab.stop()


def control(name, repo):
    """正常版本上做同样的操作，现象不应该出现；出现了，说明这个现场不是那次提交造成的。"""
    lab = Lab("/tmp/gpu-platform", with_eval=True)
    try:
        lab.start()
        lab.data[EVAL].write_text("0.001")
        lab.deploy(repo)
        RELEASES[name](lab)
        print(f"{name}：正常版本上也出现了这个现象，现场作废", flush=True)
    except RuntimeError as e:
        print(f"{name}：正常版本上没有出现（{str(e)[:60]}）", flush=True)
    finally:
        lab.stop()


def add_repos(out):
    for n, name in enumerate(CASES):
        folder = Path(out, name)
        at = datetime.strptime(json.loads((folder / "before" / "workers.json").read_text(encoding="utf-8"))["at"], "%Y-%m-%d %H:%M:%S")
        releases.make(PLATFORM, Path("/tmp/gpu-release-x"), at, shift=n)
        releases.pack(Path("/tmp/gpu-release-x"), folder / "repo.git")


if __name__ == "__main__":
    if sys.argv[1] == "--repos":
        add_repos(sys.argv[2])
        sys.exit()
    if sys.argv[1] == "--control":
        good, _ = version(None)
        for case in sys.argv[2:] or RELEASES:
            control(case, good)
        sys.exit()
    names = sys.argv[2:] or [*CASES, *RELEASES]
    with ThreadPoolExecutor(3) as pool:
        built = {n: pool.submit(version, n) for n in names if n in RELEASES}
        for f in built.values():       # 先全部构建好，免得构建抢处理器，影响演练时的续租
            f.result()
    for case in names:
        try:
            build(case, sys.argv[1], built[case].result() if case in built else None)
        except Exception as e:
            print(f"{case} 没做成：{e!r}", flush=True)
