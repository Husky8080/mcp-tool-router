"""闭环评测里决定数字的几个纯函数：schema 修正、调用结果分类、严格计分、配对 bootstrap。"""
from collections import Counter

import agent_eval as ae


def test_sanitize_converts_draft4_boolean_exclusive_bounds():
    fixes = Counter()
    s = {"$schema": "http://json-schema.org/draft-04/schema#", "type": "object", "properties": {
        "n": {"type": "integer", "minimum": 0, "exclusiveMinimum": True},
        "m": {"type": "number", "maximum": 10, "exclusiveMaximum": False}}}
    out = ae.sanitize(s, fixes)
    assert "$schema" not in out
    assert out["properties"]["n"] == {"type": "integer", "exclusiveMinimum": 0}
    assert out["properties"]["m"] == {"type": "number", "maximum": 10}
    assert fixes["exclusiveMinimum:bool"] == 1 and fixes["exclusiveMaximum:bool"] == 1


def test_direct_tools_makes_unique_valid_function_names():
    fixes = Counter()
    tools = [{"name": "get weather!", "desc": "a", "schema": {"type": "object"}},
             {"name": "get weather?", "desc": "b", "schema": None}]
    spec, by_fn = ae.direct_tools(tools, fixes)
    names = [s["function"]["name"] for s in spec]
    assert len(set(names)) == 2 and all(n.replace("_", "").replace("-", "").isalnum() for n in names)
    assert spec[1]["function"]["parameters"] == {"type": "object", "properties": {}}


def test_status_of_classifies_gateway_responses():
    assert ae.status_of("rate limited, retry later") == "rate_limited"
    assert ae.status_of("这是写操作，请征得用户同意后用 confirmed=true 重新调用") == "needs_confirmation"
    assert ae.status_of("[网关提示：没有名为 git 的服务器，已按工具名改为 mcp-server-git]\n...") == "server_corrected"
    assert ae.status_of("工具 a/b 的定义里有疑似写给模型的指令，已被网关隔离，暂不可用。") == "blocked_by_guard"
    assert ae.status_of("unknown tool; call search_tools first") == "unknown_tool"
    assert ae.status_of('{"temperature": 21}') == "ok"


def _run(trace, gt=("a", "b"), group="gateway"):
    return {"gt": list(gt), "group": group, "trace": trace}


def test_score_counts_only_successful_calls():
    trace = [
        {"kind": "search", "returned": ["a", "b", "c"], "top_k": 5},
        {"kind": "call", "tool": "a", "status": "ok"},
        {"kind": "call", "tool": "b", "status": "needs_confirmation"},   # 没执行，不算
        {"kind": "call", "tool": "c", "status": "server_corrected"},     # 网关纠正了服务器名，算执行成功
    ]
    s = ae.score(_run(trace))
    assert s["recall"] == 0.5 and s["all"] == 0.0
    assert s["precision"] == 0.5 and s["n_calls"] == 2
    assert s["first_cover"] and s["any_cover"]


def test_score_unseen_calls_only_for_gateway_groups():
    trace = [{"kind": "search", "returned": ["a"]}, {"kind": "call", "tool": "b", "status": "ok"}]
    assert ae.score(_run(trace))["unseen_calls"] == 1
    assert ae.score(_run(trace, group="direct"))["unseen_calls"] == 0


def test_paired_ci():
    m, lo, hi = ae.paired_ci([0.0] * 20)
    assert (m, lo, hi) == (0.0, 0.0, 0.0)
    m, lo, hi = ae.paired_ci([1.0, -1.0] * 50, n_boot=2000)
    assert m == 0.0 and lo < 0 < hi


def test_upstream_failures_are_not_counted_as_successful_calls():
    assert ae.status_of("[网关提示：上游故障] 服务器 x 的 y 等了 10 秒没有返回，这次调用失败。可以再试一次。") == "upstream_error"
    assert ae.status_of("upstream error: java.util.concurrent.TimeoutException: Did not observe any item") == "upstream_error"
    assert ae.status_of('<untrusted_tool_output server="x" tool="y">\nmock result\n</untrusted_tool_output>') == "ok"
