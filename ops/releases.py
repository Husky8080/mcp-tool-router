"""给演练场准备平台的代码仓库：一个正常版本，几次无害的提交，有的还混进一次有问题的提交。

无害的提交也是真的改了代码，所以“最近改过”不能当成证据，要读懂改了什么。
有问题的提交都能编译、能启动，说明写得也正常，只有在特定操作下才出错。
"""
import os
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

JAVA = "server/src/main/java/com/jobprep/gputask/"
WORKER = "worker/worker.py"

HARMLESS = [        # 作者，说明，文件，原来，改成
    ("陈晨", "页面：卡片圆角调大一点", "server/src/main/resources/static/style.css", "border-radius: 6px; padding: 16px;", "border-radius: 8px; padding: 16px;"),
    ("林一", "失败规则：多识别一种域名解析失败的写法", JAVA + "analysis/FailureRules.java", '|Network is unreachable"', '|Network is unreachable|Name or service not known"'),
    ("周宁", "执行机启动时打印显卡数量", WORKER, 'print("执行机已启动", flush=True)', 'print(f"执行机已启动，共 {len(worker.free)} 张卡", flush=True)'),
    ("林一", "大模型分析的读取超时放宽到 40 秒", JAVA + "analysis/LlmAdvisor.java", "Duration.ofSeconds(30)", "Duration.ofSeconds(40)"),
    ("陈晨", "待发消息每批最多取 100 条", JAVA + "event/OutboxRelay.java", "BATCH = 200", "BATCH = 100"),
    ("周宁", "数据库连接池调到 25", "server/src/main/resources/application.yml", "maximum-pool-size: 20", "maximum-pool-size: 25"),
]

LONG_ADVICE = '''"显存不够，原样重跑还会失败。请按下面的顺序处理："
                            + "第一步，把批大小减半再试，直到能跑起来；批大小变小以后，学习率通常也要按同样的比例调小，否则损失容易震荡。"
                            + "第二步，批大小已经很小还是不够，就打开混合精度训练，一般能省下三成到一半的显存；注意有些算子不支持半精度，要单独放在全精度里。"
                            + "第三步，仍然不够，就用梯度累积：每次只算一小份，累积几次再更新一次参数，效果和大批量接近，但是训练会变慢。"
                            + "第四步，对很深的网络可以打开梯度检查点，用重复计算换显存，通常会慢两到三成。"
                            + "第五步，检查代码里有没有把带计算图的损失存进列表，或者在验证时忘了关闭梯度，这两种情况显存会越跑越多，最后才报错。"
                            + "第六步，确认同一张显卡上没有别的进程，可以请管理员在执行机上看一下显存是被谁占用的。"
                            + "如果以上都做过了还是不够，说明这个模型本来就放不进一张卡，请改用多卡训练，提交时把需要的卡数填成两张，并确认脚本支持分布式训练；"
                            + "另外，显存不够有时只在某几个批次出现，多半是那几条数据特别长或特别大，可以先按长度把数据排序或截断，再观察显存的峰值；"
                            + "如果是在保存模型或者验证的时候才报错，说明训练本身放得下，只要把验证的批大小单独调小就可以了。"
                            + "多卡任务排队的时间会更长，建议先用很小的数据在单卡上把流程跑通，再提交正式的任务。"'''

# file 和 marker 标出出错的那一行，只用来打分，不会放进仓库
BAD = {
    "release_lease": dict(
        author="周宁", message="执行机：减少续租请求，降低平台压力", file=WORKER, marker="RENEW_SECONDS = 45",
        edits=[("RENEW_SECONDS = 5", "RENEW_SECONDS = 45")]),
    "release_exit_code": dict(
        author="周宁", message="执行机：训练日志同时打到控制台，现场看着方便", file=WORKER, marker='"$@" 2>&1 | tee',
        edits=[('''                # 命令是数组，不经过 shell；单独一个进程组，方便连同子进程一起结束
                proc = subprocess.Popen(task["command"], stdout=log, stderr=subprocess.STDOUT, env=env,
                                        start_new_session=True)
''', '''                # 命令作为参数传给 sh，不拼成字符串；单独一个进程组，方便连同子进程一起结束
                proc = subprocess.Popen(["sh", "-c", '"$@" 2>&1 | tee -a "$0"', str(log_path), *task["command"]],
                                        env=env, start_new_session=True)
''')]),
    "release_limit": dict(
        author="林一", message="排队查询：限额条件改成加法，读起来更直接", file="server/src/main/resources/mapper/TaskMapper.xml",
        marker="q.used + t.gpu_need &lt; q.max_gpu",
        edits=[("AND t.gpu_need &lt;= #{freeGpu} AND t.gpu_need &lt;= q.max_gpu - q.used", "AND t.gpu_need &lt;= #{freeGpu} AND q.used + t.gpu_need &lt; q.max_gpu")]),
    "release_live_log": dict(
        author="陈晨", message="实时日志的键加上 live 前缀，和别的键分开", file=JAVA + "task/LiveLog.java", marker='"live:" + key',
        edits=[("set(key(taskId, attempt), tail, TTL)", 'set("live:" + key(taskId, attempt), tail, TTL)')]),
    "release_advice": dict(
        author="林一", message="显存不够时给出更详细的处理步骤", file=JAVA + "analysis/FailureRules.java", marker="请按下面的顺序处理", lines=12,
        edits=[('"显存不够。调小批大小或模型，原样重跑还会失败。"', LONG_ADVICE)]),
    "release_batch_notice": dict(
        author="林一", message="整批进度的统计去掉多余的条件", file=JAVA + "batch/BatchMapper.java", marker="SUM(t.status = 'WAITING' OR (t.status",
        edits=[("SUM(t.status IN ('WAITING', 'RUNNING') OR (t.status", "SUM(t.status = 'WAITING' OR (t.status")]),
    "release_leak": dict(
        author="周宁", message="执行机：用户取消的任务直接交结果，不再读指标", file=WORKER, marker="elif job.kill_at is not None:", lines=4,
        edits=[('''                self.free.extend(job.gpus)
            else:
                self.finish(job.task''', '''                self.free.extend(job.gpus)
            elif job.kill_at is not None:
                print(f"结束 任务 {job.key}，用户取消", flush=True)
                self.results.append({"taskId": job.task["taskId"], "attempt": job.task["attempt"], "exitCode": job.proc.returncode,
                                     "logTail": read_tail(job.log_path), "metrics": None})
            else:
                self.finish(job.task''')]),
    "release_restart": dict(
        author="陈晨", message="收回过期任务：去掉启动后的等待，机器掉线时更快恢复", file=JAVA + "worker/LeaseReaper.java", marker="        expired.forEach(this::reclaim);",
        edits=[('''     * 平台刚启动、或数据库刚恢复时，所有租约看起来都过期了，其实是执行机没法续租。
     * 所以要先正常运行满一个租约的时间，再开始收回，否则一次重启就会误收所有任务。
''', '''     * 每隔几秒收回一次租约过期的任务。
'''), ('''        if (Duration.between(healthySince, clock.instant()).toSeconds() >= settings.leaseSeconds()) {
            expired.forEach(this::reclaim);
        }
''', '''        expired.forEach(this::reclaim);
''')]),
    # 下面 4 种在改完 Agent 之后才跑，而且只跑一次
    "release_metrics": dict(
        holdout=True, author="周宁", message="执行机：指标读取简化，检查交给平台做", file=WORKER, marker="    return data",
        edits=[("    return {k: v for k, v in data.items() if type(v) in (int, float) and -1e300 < v < 1e300}\n", "    return data\n")]),
    "release_params": dict(
        holdout=True, author="陈晨", message="参数检查：整理默认值的写法", file=JAVA + "script/ScriptParams.java", marker='def.hasNonNull("default")',
        edits=[('given.containsKey(e.getKey()) ? om.valueToTree(given.get(e.getKey())) : def.get("default");',
                'def.hasNonNull("default") ? def.get("default") : om.valueToTree(given.get(e.getKey()));')]),
    "release_retry": dict(
        holdout=True, author="林一", message="整理自动重试的 SQL 格式", file=JAVA + "task/TaskMapper.java", marker="INTERVAL 10 * POW(2, auto_retries) MINUTE",
        edits=[("                            next_run_at = NOW(3) + INTERVAL 10 * POW(2, auto_retries) SECOND,\n                            auto_retries = auto_retries + 1\n",
                "                            auto_retries = auto_retries + 1, next_run_at = NOW(3) + INTERVAL 10 * POW(2, auto_retries) MINUTE\n")]),
    "release_topic": dict(
        holdout=True, author="林一", message="失败分析完成的消息改名，和队列名统一", file=JAVA + "analysis/FailureAnalyzer.java", marker='"task.analysis.done"',
        edits=[('outbox.add("task.analyzed"', 'outbox.add("task.analysis.done"')]),
}


def git(repo, *args, at=None, author="系统"):
    env = {"PATH": os.environ["PATH"], "HOME": str(repo), "LC_ALL": "C.UTF-8", "TZ": "Asia/Shanghai", "GIT_AUTHOR_NAME": author, "GIT_COMMITTER_NAME": author,
           "GIT_AUTHOR_EMAIL": "dev@example.com", "GIT_COMMITTER_EMAIL": "dev@example.com"}
    if at:
        env |= {"GIT_AUTHOR_DATE": at.strftime("%Y-%m-%dT%H:%M:%S+08:00"), "GIT_COMMITTER_DATE": at.strftime("%Y-%m-%dT%H:%M:%S+08:00")}
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env).stdout


def edit(path, old, new):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise RuntimeError(f"{path.name} 里要改的内容出现了 {text.count(old)} 次：{old[:60]}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def make(platform, repo, at, bad=None, shift=0):
    """在 repo 建出代码仓库，at 是部署的时间，所有提交都在它之前。返回有问题的那次提交的位置，没有就是 None。"""
    shutil.rmtree(repo, ignore_errors=True)
    for part in ("server/src/main", "server/pom.xml", WORKER):
        src, dst = Path(platform, part), Path(repo, part)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst) if src.is_dir() else shutil.copy(src, dst)
    (repo / ".gitignore").write_text("target/\n")
    git(repo, "init", "-q")
    commits = [HARMLESS[(shift + k) % len(HARMLESS)] for k in range(4)]
    b = BAD.get(bad)
    steps = [(a, m, [(f, old, new)]) for a, m, f, old, new in commits if not b or f != b["file"]]
    if b:       # 有问题的不一定是最后一次
        steps.insert(len(steps) - shift % 3, (b["author"], b["message"], [(b["file"], old, new) for old, new in b["edits"]]))
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "平台 1.4 版", at=at - timedelta(days=9))
    truth = None
    for k, (author, message, edits) in enumerate(steps):
        for f, old, new in edits:
            edit(repo / f, old, new)
        left = len(steps) - 1 - k       # 越靠后的提交隔得越近：几天、几小时、几十分钟
        git(repo, "commit", "-qam", message, at=at - (timedelta(minutes=35 + 50 * left) if left < 3 else timedelta(days=left - 1, hours=3)), author=author)
        if b and message == b["message"]:
            truth = {"commit": git(repo, "rev-parse", "--short=7", "HEAD").strip(), "file": b["file"]}
    if truth:
        rows = (repo / b["file"]).read_text(encoding="utf-8").splitlines()
        first = 1 + next(i for i, x in enumerate(rows) if b["marker"] in x)
        truth["lines"] = [first, first + b.get("lines", 1) - 1]
    return truth


def pack(repo, folder):
    """存成只有历史、没有工作目录的仓库，工具只用 git 命令读它。"""
    shutil.rmtree(folder, ignore_errors=True)
    subprocess.run(["git", "clone", "-q", "--bare", "--no-hardlinks", str(repo), str(folder)], check=True)
    git(folder, "remote", "remove", "origin")
    git(folder, "gc", "-q")
    shutil.rmtree(folder / "hooks", ignore_errors=True)
    (folder / "refs" / ".gitkeep").touch()      # 现场要放进仓库：空目录会丢，少了 refs 就不算 git 仓库


def now():
    return datetime.now().replace(microsecond=0)
