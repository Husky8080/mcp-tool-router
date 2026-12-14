"""调用方权限的端到端检查：用两个 API Key 通过真实 MCP 协议连网关。
受限的 Key 只允许 ALLOWED 里的服务器且只读；管理员 Key 不受限。打印每项检查的 PASS/FAIL。

用法：python acl_check.py <网关 URL> <管理员 Key> <受限 Key> <允许的服务器,逗号分隔> <允许服务器上的写工具> <不允许的服务器> <其上的只读工具>
"""
import asyncio
import sys
from contextlib import AsyncExitStack

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

QUERIES = ["search the web for news", "read a file from disk", "create a github issue", "get weather forecast",
           "send an email", "query a database"]


async def session(stack, url, key):
    r, w, _ = await stack.enter_async_context(streamablehttp_client(url, headers={"Authorization": f"Bearer {key}"}))
    s = await stack.enter_async_context(ClientSession(r, w))
    await s.initialize()
    return s


def text(rr):
    return "".join(getattr(c, "text", "") for c in rr.content)


async def main(url, admin, ci, allowed, write_tool, other, other_tool):
    async with AsyncExitStack() as stack:
        a = await session(stack, url, admin)
        c = await session(stack, url, ci)
        await checks(a, c, set(allowed.split(",")), write_tool, other, other_tool)


async def checks(a, c, allowed, write_tool, other, other_tool):
    res = []
    seen_a, seen_c = set(), set()
    for q in QUERIES:
        for s, seen in ((a, seen_a), (c, seen_c)):
            rr = await s.call_tool("search_tools", {"query": q, "top_k": 10})
            seen |= {x["server"] for x in (rr.structuredContent or {}).get("tools", [])}
    res.append(("受限 Key 检索结果只含允许的服务器", seen_c <= allowed and bool(seen_c), sorted(seen_c)))
    res.append(("管理员 Key 检索结果不受限", len(seen_a - allowed) > 0, len(seen_a)))
    rr = await c.call_tool("call_tool", {"server": other, "tool": other_tool, "arguments": {}})
    res.append(("受限 Key 调用不允许的服务器被拒绝", rr.isError and "没有权限" in text(rr), text(rr)[:60]))
    rr = await c.call_tool("call_tool", {"server": sorted(allowed)[0], "tool": write_tool, "arguments": {}, "confirmed": True})
    res.append(("受限 Key 调用写工具被拒绝（即使 confirmed）", rr.isError and "只读" in text(rr), text(rr)[:60]))
    rr = await a.call_tool("call_tool", {"server": other, "tool": other_tool, "arguments": {}})
    res.append(("管理员 Key 调用同一工具成功", not rr.isError, text(rr)[:60]))
    for name, ok, detail in res:
        print("PASS" if ok else "FAIL", name, "|", detail)
    print("ACL_CHECK", "OK" if all(x[1] for x in res) else "FAILED")


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:8]))
