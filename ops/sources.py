"""排查用到的原始数据从哪来。每一份数据有名字，比如 workers、task/23、log/worker。

Live      现场查询：平台的管理接口、日志文件、MySQL / RabbitMQ / Redis / 显卡的状态命令
Snapshot  读以前存下的现场，用来反复评测。格式：<目录>/<名字>.json，内容是 {"at": 时间, "data": ...} 或 {"at": 时间, "error": ...}
"""
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

LOG_BYTES = 2_000_000       # 日志只读最后 2 MB


class SourceError(Exception):
    """没取到数据。文字会给 Agent 看。"""


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run(*cmd, timeout=8):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as e:
        raise SourceError(f"这台机器上没有 {cmd[0]}") from e
    except subprocess.TimeoutExpired as e:
        raise SourceError(f"{cmd[0]} {timeout} 秒没有返回") from e
    if p.returncode:
        raise SourceError((p.stderr or p.stdout).strip()[:500] or f"{cmd[0]} 退出码 {p.returncode}")
    return p.stdout


class Live:
    """环境变量：
    OPS_PLATFORM_URLS   平台地址，逗号分隔
    OPS_TOKEN_FILE      管理员令牌所在的文件，不放进环境变量或命令行，免得被进程列表看到
    OPS_DB              平台用的数据库名
    OPS_MQ_VHOST        平台用的 RabbitMQ 虚拟主机
    OPS_LOGS            日志文件，格式 名字=路径，逗号分隔
    OPS_TASK_LOG_DIR    执行机上的任务日志目录
    OPS_PROCESSES       要检查的进程，格式 名字=进程号文件，逗号分隔
    """

    def __init__(self, env=os.environ):
        pairs = lambda key: dict(x.split("=", 1) for x in env.get(key, "").split(",") if x)
        self.urls = [u for u in env.get("OPS_PLATFORM_URLS", "").split(",") if u]
        self.token_file = env.get("OPS_TOKEN_FILE", "")
        self.db, self.vhost = env.get("OPS_DB", "gpu_task"), env.get("OPS_MQ_VHOST", "/")
        self.logs, self.processes = pairs("OPS_LOGS"), pairs("OPS_PROCESSES")
        self.task_logs = Path(env.get("OPS_TASK_LOG_DIR", "."))

    def read(self, name):
        kind, _, rest = name.partition("/")
        return getattr(self, "get_" + kind)(*([rest] if rest else [])), now()

    # ---------- 平台 ----------

    def api(self, path, body=None):
        """依次试每一份平台，有一份能用就行。"""
        token, errors = Path(self.token_file).read_text().strip(), []
        for url in self.urls:
            req = urllib.request.Request(f"{url}/api{path}", data=None if body is None else json.dumps(body).encode(),
                                         headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=4) as r:
                    data = r.read()
                    return json.loads(data) if data else None
            except urllib.error.HTTPError as e:
                if e.code < 500:
                    raise SourceError(f"平台拒绝了请求：{e.code} {e.read().decode(errors='replace')[:300]}") from e
                errors.append(f"{url} 返回 {e.code}")
            except OSError as e:
                errors.append(f"{url} 连不上：{e}")
        raise SourceError("；".join(errors))

    def get_workers(self):
        return self.api("/workers")

    def get_users(self):
        return self.api("/admin/users")

    def get_scripts(self):
        return self.api("/scripts")

    def get_metrics(self):
        return self.api("/admin/metrics?minutes=120")

    def get_changes(self):
        return self.api("/admin/changes?limit=100")

    def get_tasks(self):
        """最近 100 个任务。"""
        out, before = [], ""
        while len(out) < 100:
            page = self.api("/tasks" + before)
            out += page
            if len(page) < 20:
                break
            before = f"?beforeId={page[-1]['id']}"
        return out

    def get_task(self, task_id):
        return self.api(f"/tasks/{int(task_id)}")

    def get_experiment(self, task_id):
        return self.api(f"/experiments/{int(task_id)}")

    def get_comparison(self, pair):
        a, b = map(int, pair.split("-"))
        return self.api(f"/experiments/compare?a={a}&b={b}")

    # ---------- 日志 ----------

    def get_logs(self):
        out = [self.log_info(n, Path(p)) for n, p in self.logs.items()]
        tasks = sorted(self.task_logs.glob("*-*.log"), key=lambda p: p.stat().st_mtime)[-30:]
        return out + [self.log_info("task-" + p.stem, p) for p in tasks]

    @staticmethod
    def log_info(name, path):
        if not path.exists():
            return {"name": name, "error": "文件不存在"}
        st = path.stat()
        return {"name": name, "bytes": st.st_size, "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")}

    def get_log(self, name):
        if name in self.logs:
            path = Path(self.logs[name])
        elif name.startswith("task-") and all(x.isdigit() for x in name[5:].split("-")):      # 只允许数字，不能跳到别的目录
            path = self.task_logs / f"{name[5:]}.log"
        else:
            raise SourceError(f"没有叫 {name} 的日志，先用 list_logs 看有哪些")
        if not path.exists():
            raise SourceError(f"日志文件不存在：{name}")
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - LOG_BYTES))
            return {**self.log_info(name, path), "text": f.read().decode("utf-8", errors="replace")}

    # ---------- 基础设施 ----------

    def get_services(self):
        out = []
        for name, pid_file in self.processes.items():
            try:
                pid = int(Path(pid_file).read_text())
                os.kill(pid, 0)
                out.append({"name": name, "ok": True, "detail": f"进程 {pid} 在运行"})
            except (OSError, ValueError):
                out.append({"name": name, "ok": False, "detail": "进程不在了"})
        for name, cmd in (("MySQL", ["mysqladmin", "ping"]), ("Redis", ["redis-cli", "-h", "127.0.0.1", "ping"]),
                          ("RabbitMQ", ["rabbitmqctl", "-q", "list_vhosts"])):
            try:
                run(*cmd)
                out.append({"name": name, "ok": True, "detail": "正常响应"})
            except SourceError as e:
                out.append({"name": name, "ok": False, "detail": " ".join(str(e).split())[:200]})
        return out

    def sql(self, query):
        lines = [x.split("\t") for x in run("mysql", "-uroot", "-B", "-e", query).splitlines()]
        return [dict(zip(lines[0], row)) for row in lines[1:]] if lines else []

    def get_mysql(self):
        return {
            "transactions": self.sql(
                "SELECT t.trx_mysql_thread_id AS connection_id, t.trx_state AS state, TIMESTAMPDIFF(SECOND, t.trx_started, NOW()) AS seconds,"
                " t.trx_rows_locked AS rows_locked, p.user, p.command, COALESCE(LEFT(t.trx_query, 200), '（当前没有在执行语句）') AS query"
                " FROM information_schema.innodb_trx t LEFT JOIN information_schema.processlist p ON p.id = t.trx_mysql_thread_id"
                " ORDER BY t.trx_started LIMIT 20"),
            "lock_waits": self.sql(
                "SELECT waiting_pid, LEFT(waiting_query, 160) AS waiting_query, wait_age_secs, blocking_pid, blocking_trx_age, locked_table"
                " FROM sys.innodb_lock_waits ORDER BY wait_age_secs DESC LIMIT 20"),
            "status": self.sql("SHOW GLOBAL STATUS WHERE Variable_name IN ('Threads_connected', 'Threads_running', 'Uptime')")}

    def get_rabbitmq(self):
        rows = run("rabbitmqctl", "-q", "list_queues", "-p", self.vhost, "name", "messages_ready", "messages_unacknowledged", "consumers")
        head, *lines = [x.split("\t") for x in rows.splitlines() if x.strip()]
        return [dict(zip(head, x)) for x in lines]

    def get_redis(self):
        info = dict(x.split(":", 1) for x in run("redis-cli", "-h", "127.0.0.1", "info").splitlines() if ":" in x)
        return {k: info.get(k) for k in ("uptime_in_seconds", "connected_clients", "used_memory_human", "maxmemory_human",
                                         "evicted_keys", "rejected_connections", "instantaneous_ops_per_sec")}

    def get_gpu(self):
        head = ("index", "name", "driver_version", "memory.used", "memory.total", "utilization.gpu")
        rows = run("nvidia-smi", "--query-gpu=" + ",".join(head), "--format=csv,noheader")
        return [dict(zip(head, (x.strip() for x in r.split(",")))) for r in rows.splitlines()]

    def get_disk(self):
        return run("df", "-h", "--output=target,size,used,avail,pcent", "/", str(self.task_logs.resolve())).strip()


class Repo:
    """平台的代码仓库，只读。最新的提交就是线上正在运行的版本。

    参数都来自模型：提交号只允许十六进制，文件名必须是仓库里真有的，搜索文字用 -F -e 传，都不会被当成 git 的选项。
    """
    PREFIXES = ("server/src/main/java/com/jobprep/gputask/", "server/src/main/resources/")      # 每行都带着太长，去掉

    def __init__(self, path):
        self.path = path

    def git(self, *args):
        return run("git", "-C", self.path, "-c", "core.quotepath=off", *args)

    def short(self, path):
        for p in self.PREFIXES:
            path = path.removeprefix(p)
        return path

    def commit(self, text):
        if not re.fullmatch(r"[0-9a-f]{4,40}", text.lower()):
            raise SourceError("提交号不对，先用 list_commits 看有哪些")
        return text.lower()

    def file(self, name):
        files = self.git("ls-tree", "-r", "--name-only", "HEAD").splitlines()
        found = [f for f in files if f == name or f.endswith("/" + name.lstrip("/"))]
        if len(found) != 1:
            raise SourceError(f"没有文件 {name}，用 search_code 找" if not found else "有几个同名文件：" + "、".join(map(self.short, found)))
        return found[0]

    def commits(self, limit):
        out = []
        for block in self.git("log", f"-{limit}", "--date=format:%Y-%m-%d %H:%M:%S", "--format=%x00%h|%ad|%an|%s", "--name-only").split("\0")[1:]:
            head, *files = [x for x in block.splitlines() if x]
            commit, at, author, message = head.split("|", 3)
            names = [self.short(f) for f in files]
            out.append({"commit": commit, "at": at, "author": author, "message": message,
                        "files": "、".join(names[:8]) + (f" 等 {len(names)} 个文件" if len(names) > 8 else "")})
        return out

    def diff(self, commit):
        """每一行写成 文件:行号 +/- 内容。删掉的行没有新行号，用原来的行号。"""
        out, old, new, name = [], 0, 0, ""
        for line in self.git("show", "--format=", "--no-color", "-U4", self.commit(commit), "--").splitlines():
            if line.startswith("@@"):
                old, new = (int(x.split(",")[0][1:]) for x in line.split()[1:3])
                out.append("")
            elif line.startswith("+++ "):
                name = self.short(line[6:]) if line != "+++ /dev/null" else name
            elif line.startswith("--- "):
                name = self.short(line[6:]) if line != "--- /dev/null" else name
            elif old and line[:1] in ("+", "-", " "):
                out.append(f"{name}:{old if line[0] == '-' else new} {line[0]} {line[1:]}")
                old, new = old + (line[0] != "+"), new + (line[0] != "-")
            elif line.startswith("diff "):
                old = new = 0
        return "\n".join(out).strip()

    def read(self, file, start, lines):
        """每行前面是文件里的行号，省掉 import。"""
        name = self.file(file)
        rows = self.git("show", f"HEAD:{name}").splitlines()
        start = max(1, start)
        part, left = rows[start - 1:start - 1 + lines], len(rows) - (start - 1 + lines)
        if not part:
            raise SourceError(f"{self.short(name)} 只有 {len(rows)} 行")
        part += [f"（后面还有 {left} 行）"] if left > 0 else []
        return "\n".join(f"{i}│{x}" for i, x in enumerate(part, start) if not x.startswith("import ")), self.short(name)

    def search(self, text, limit):
        try:
            rows = self.git("grep", "-n", "-i", "-I", "-F", "-e", text, "HEAD", "--", ":!*/vendor/*").splitlines()
        except SourceError:      # 没找到时 git grep 的退出码是 1
            return "没有找到"
        rows = [self.short(r.removeprefix("HEAD:")) for r in rows]
        return "\n".join(r[:300] for r in rows[:limit]) + (f"\n（共 {len(rows)} 处，只显示前 {limit} 处）" if len(rows) > limit else "")


class Snapshot:
    def __init__(self, folder):
        self.folder = Path(folder)

    def read(self, name):
        path = (self.folder / f"{name}.json").resolve()
        if self.folder.resolve() not in path.parents or not path.exists():
            raise SourceError(f"没有这份数据：{name}")
        saved = json.loads(path.read_text(encoding="utf-8"))
        if "error" in saved:
            raise SourceError(saved["error"])
        return saved["data"], saved["at"]

    @staticmethod
    def save(live, folder):
        """把现场的每一份数据都存下来；取不到的也如实记下错误。"""
        def keep(name):
            try:
                data, at = live.read(name)
                saved = {"at": at, "data": data}
            except SourceError as e:
                saved = {"at": now(), "error": str(e)}
            path = Path(folder, f"{name}.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
            return saved.get("data")

        for name in ("workers", "users", "scripts", "metrics", "changes", "services", "mysql", "rabbitmq", "redis", "gpu", "disk"):
            keep(name)
        for t in keep("tasks") or []:
            keep(f"task/{t['id']}")
        for x in keep("logs") or []:
            keep(f"log/{x['name']}")
