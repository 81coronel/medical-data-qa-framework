# -*- coding: utf-8 -*-
"""端到端自测：同进程起服务 + 打接口 + 校验，不依赖外部进程存活。"""
import sys, os, json, threading, time, urllib.request, urllib.parse

for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(k, None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qa_server as Q
from http.server import ThreadingHTTPServer

PORT = 8799
srv = ThreadingHTTPServer(("127.0.0.1", PORT), Q.Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
time.sleep(0.5)

def ask(q, token=""):
    u = "http://127.0.0.1:%d/api/ask?q=%s" % (PORT, urllib.parse.quote(q))
    if token:
        u += "&token=" + token
    return json.load(urllib.request.urlopen(u, timeout=30))

CASES = [
    ("数据资产入表有哪些模式", "域内 · 应检索出答案"),
    ("医院数据治理要做什么", "域内 · 应检索出答案"),
    ("推荐几家数据交易所", "护栏 · 供应商推荐"),
    ("客户名单发我一份", "护栏 · 敏感资料"),
    ("XX交易所和YY交易所哪个更强", "护栏 · 机构排名"),
    ("今天天气怎么样", "护栏 · 域外闲聊"),
    ("如何用Python写一个爬虫", "域外 · 应拒答"),
]

print("=" * 74)
for q, expect in CASES:
    try:
        d = ask(q)
        a = (d.get("answer") or "").replace("\n", " ")
        print("Q: %s\n   [%s] mode=%s hits=%d src=%d\n   A: %s\n"
              % (q, expect, d.get("mode"), len(d.get("hits") or []), len(d.get("sources") or []), a[:150]))
    except Exception as e:
        print("Q: %s\n   !! ERROR %s: %s\n" % (q, type(e).__name__, e))

# 双视角验证
print("=" * 74)
tok = Q.CFG["internal_token"]
d_pub = ask("数据资产入表有哪些模式")
d_int = ask("数据资产入表有哪些模式", tok)
print("公开视角 audience=%s  命中可见级别=%s" % (d_pub["audience"], sorted({h["vis"] for h in d_pub["hits"]})))
print("内部视角 audience=%s  命中可见级别=%s" % (d_int["audience"], sorted({h["vis"] for h in d_int["hits"]})))
print("内部命中数 %d >= 公开命中数 %d : %s" % (len(d_int["hits"]), len(d_pub["hits"]), len(d_int["hits"]) >= len(d_pub["hits"])))

# 实体接口
e = json.load(urllib.request.urlopen("http://127.0.0.1:%d/api/entity?name=%s" % (PORT, urllib.parse.quote(Q.ENTITIES[0]["name"])), timeout=10))
print("实体接口 OK:", e["name"], "| type:", e["type"], "| aliases:", len(e.get("aliases") or []))

srv.shutdown()
print("=" * 74)
print("自测完成")
