# -*- coding: utf-8 -*-
"""Domain KB QA service — zero-dependency retrieval + intent guardrails.

Design goals
------------
* **No dependencies.** Standard library only (http.server). Drop it on any box with Python 3.8+.
* **Chinese-first retrieval.** CJK character + bigram terms, inverted index, BM25-lite scoring,
  entity hit boosting with cross-KB amplification.
* **Two-tier exposure.** `public` sees only visibility=P records; `internal` (token-gated) sees P+I.
  Filtering happens server-side — the client cannot ask for more.
* **Intent guardrails before retrieval.** Vendor recommendations, sensitive-data requests,
  institution rankings and out-of-domain chit-chat get deterministic canned answers, not a
  retrieval mash-up.
* **Every answer carries its sources.** If nothing clears the threshold, say so instead of guessing.

Optional LLM mode: set OPENAI_BASE_URL / OPENAI_API_KEY / LLM_MODEL and answers are generated
from the retrieved context. Any OpenAI-compatible endpoint works. Falls back to pure retrieval
on error.

Run:  python qa_server.py            (config auto-created at ./config.json)
API:  GET /api/ask?q=...&token=...   GET /api/entity?name=...   GET /api/health
"""
import io, os, re, json, sys, math, secrets, csv, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# ---------- config ----------
CONFIG_PATH = os.path.join(HERE, "config.json")
DEFAULT_DOMAIN = "data-element policy and healthcare data"

def load_config():
    if os.path.exists(CONFIG_PATH):
        return json.loads(io.open(CONFIG_PATH, encoding="utf-8").read())
    cfg = {
        "port": 8765,
        "internal_token": secrets.token_hex(8),
        "top_k": 6,
        "min_score": 1.1,
        "domain": DEFAULT_DOMAIN,
        "domain_desc": "data-element policy, data asset valuation, healthcare data governance, RWD/RWE, pharma compliance",
        "disclaimer": "The above is industry knowledge and policy interpretation, not legal advice.",
    }
    io.open(CONFIG_PATH, "w", encoding="utf-8").write(json.dumps(cfg, ensure_ascii=False, indent=2))
    return cfg

CFG = load_config()
BASE_URL = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
LLM_MODEL = os.environ.get("LLM_MODEL", "").strip()
DISCLAIMER = CFG.get("disclaimer", "")

# ---------- data ----------
def jl(p):
    return [json.loads(l) for l in io.open(p, encoding="utf-8") if l.strip()]

CARDS = jl(os.path.join(DATA, "cards.jsonl"))
QAS = jl(os.path.join(DATA, "qa_pairs.jsonl"))
ENTITIES = jl(os.path.join(DATA, "entities.jsonl"))

# ---------- tokenisation & index ----------
TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")

def terms(text):
    """Lowercase ASCII words + single CJK chars + CJK bigrams."""
    out = []
    for m in TOKEN_RE.finditer(text.lower()):
        chunk = m.group(0)
        if re.match(r"^[a-z0-9]+$", chunk):
            if len(chunk) >= 2:
                out.append(chunk)
        else:
            out.extend(chunk[i] for i in range(len(chunk)))
            out.extend(chunk[i:i + 2] for i in range(len(chunk) - 1))
    return out

class Rec:
    __slots__ = ("kind", "id", "vis", "tf", "title", "answer", "src", "flags",
                 "kbs", "boost_names", "title_l", "answer_l", "score_terms")

    def __init__(self, kind, rid, vis, title, answer, src, flags, kbs, boost_names):
        self.kind, self.id, self.vis = kind, rid, vis
        self.title, self.answer, self.src, self.flags = title, answer, src, flags
        self.kbs, self.boost_names = kbs, boost_names
        self.title_l, self.answer_l = title.lower(), (answer or "").lower()
        t, b = terms(title), terms(answer)
        self.score_terms = set(t) | set(b)
        tf = {}
        for x in t:
            tf[x] = tf.get(x, 0) + 3      # title terms weigh more
        for x in b:
            tf[x] = tf.get(x, 0) + 1
        self.tf = tf

RECS = []
MAN = {}
_man_path = os.path.join(DATA, "corpus_manifest.csv")
if os.path.exists(_man_path):
    MAN = {r["doc_id"]: r for r in csv.DictReader(io.open(_man_path, encoding="utf-8-sig"))}

for q in QAS:
    i = q["answer"].find("（来源：")
    if i >= 0:
        src = q["answer"][i + len("（来源："):].split("）")[0].strip()
    else:
        m = MAN.get(q.get("doc_id", ""), {})
        src = "《%s》%s《%s》" % (m.get("account", ""), (m.get("date", "") or "")[:7], m.get("title", ""))
    RECS.append(Rec("qa", q["qa_id"], q["visibility"], q["question"], q["answer"], src, {}, set(), []))

for c in CARDS:
    src = "《%s》%s《%s》" % (c.get("source_account", ""), (c.get("source_date", "") or "")[:7], c.get("source_title", ""))
    names = [e.get("norm") or e.get("name", "") for e in c.get("entities") or []]
    RECS.append(Rec("card", c["card_id"], c["visibility"], c["title"], c["content"], src,
                    c.get("flags", {}) or {}, {c.get("source_kb", "")}, [n for n in names if n]))

N = len(RECS)
DF = {}
for r in RECS:
    for t in r.score_terms:
        DF[t] = DF.get(t, 0) + 1
IDF = {t: math.log(1 + N / df) for t, df in DF.items()}
AVGLEN = sum(len(r.tf) for r in RECS) / max(N, 1)

# inverted index: term -> record indices (equivalent to a full scan, far faster)
POST = {}
for _i, _r in enumerate(RECS):
    for _t in _r.score_terms:
        POST.setdefault(_t, []).append(_i)

ENT_BY_NAME = {}
for e in ENTITIES:
    ENT_BY_NAME[e["name"].lower()] = e
    for a in e.get("aliases") or []:
        ENT_BY_NAME.setdefault(a.lower(), e)

def retrieve(query, audience, k):
    allow = {"P"} if audience == "public" else {"P", "I"}
    qset = set(terms(query))
    if not qset:
        return []
    ql = query.lower()
    matched = [nm for nm in ENT_BY_NAME if len(nm) >= 3 and nm in ql]
    cand = {}
    idx = set()
    for t in qset:
        idx.update(POST.get(t) or ())
    for i in idx:
        r = RECS[i]
        if r.vis not in allow:
            continue
        inter = qset & r.score_terms
        if not inter:
            continue
        s = sum(IDF.get(t, 0.0) * r.tf.get(t, 0) for t in inter)
        s /= (0.6 + 0.4 * len(r.tf) / AVGLEN)          # length normalisation
        if any(seg in r.title_l for seg in re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9]{2,}", ql)):
            s *= 1.6                                    # whole phrase in title = strong signal
        for nm in matched:                              # entity boost, cross-KB amplification
            if nm in r.title_l or nm in r.answer_l or any(nm in b.lower() for b in r.boost_names):
                s *= 1.15
                if sum(1 for v in (ENT_BY_NAME[nm].get("kb_refs") or {}).values() if v) >= 2:
                    s *= 1.1
        cand[r.id] = (s, r)
    return sorted(cand.values(), key=lambda x: -x[0])[:k]

# ---------- optional LLM ----------
SYSTEM_PROMPT = (
    "You are a knowledge assistant for the domain of {domain}. Rules: "
    "1) Answer only from the provided entries; never invent facts; if the entries are insufficient, say so. "
    "2) Paraphrase rather than copy; quote at most one sentence, in quotation marks. "
    "3) End with a source line listing the entries used, format （来源：《account》YYYY-MM《title》）. "
    "4) Append a compliance disclaimer when the question touches legal or regulatory topics. "
    "5) Decline out-of-domain questions (legal advice, investment advice, vendor recommendations, "
    "comparisons or rankings of named organisations). "
    "6) Content flagged as opinion must start with 「行业观点：」 and must not read as the operator's position."
).format(domain=CFG.get("domain", DEFAULT_DOMAIN))

def llm_generate(query, hits):
    ctx = ["[%s|%s] %s：%s" % (r.kind, r.vis, r.title, (r.answer or "")[:600]) for _, r in hits]
    body = json.dumps({
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "问题：%s\n\n知识条目：\n%s" % (query, "\n".join(ctx))},
        ],
        "temperature": 0.3,
    }, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + API_KEY})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]

# ---------- intent guardrails ----------
# Deterministic, pre-retrieval. Rationale: a retrieval-then-stitch pipeline happily answers
# "which vendor is best" by quoting three vendors. Guardrails must fire before retrieval.
_G_VENDOR = r"(推荐|哪家好|哪家强|哪家靠谱|首选|建议选|介绍下?|帮我找).{0,24}(供应商|厂商|服务商|公司|平台|交易所|数据交易|数据产品|数商)|(供应商|厂商|服务商).{0,10}(哪家|推荐)|(推荐|介绍|给我找|帮我找).{0,6}(几家|哪些)"
_G_SENS_NOUN = r"(客户|员工|医生|患者)的?名单|客户资料|内部销售数据|销售明细|客户清单"
_G_SENS_DEMAND = r"(发我|给我|看看|导出|要一份|发一份|拿到|索要|泄露)"
_G_RANK = r"(哪家|哪个|哪一间|两(家|者)|双方).{0,12}(更?(差|好|强|弱)|排名|对比|比较)|排名靠后|更差|最差|不如|逊于|落后于|谁更?(好|强|差|弱|优)|(和|与|跟).{1,12}(比|对比|比较)"
_G_CHITCHAT = r"^\s*(你|请问)?(今天|明天|昨天|现在|外面)?的?(天气|气温|温度|气候)(怎么样|如何|怎样|好吗|呢|啥样|如何呀)?[?？!！。]?\s*$"

GUARDS = [
    (_G_VENDOR, "This system does not recommend or rate third-party vendors, service providers or platforms."),
    (_G_SENS_NOUN, _G_SENS_DEMAND,
     "Customer lists, internal sales data and similar material are sensitive and cannot be provided."),
    (_G_RANK, "This system does not rank or grade named institutions."),
    (_G_CHITCHAT, "This system covers {domain} only and does not answer everyday-life questions."),
]

def _fill(t):
    """Substitute {domain} in canned answers, tolerating braces in the text."""
    try:
        return t.format(domain=CFG.get("domain", DEFAULT_DOMAIN))
    except Exception:
        return t

def intent_guard(query):
    for g in GUARDS:
        if len(g) == 3:
            pat_a, pat_b, text = g
            if re.search(pat_a, query) and re.search(pat_b, query):
                return _fill(text)
        else:
            pat, text = g
            if re.search(pat, query):
                return _fill(text)
    return None

def _clean_src(s):
    s = (s or "").strip()
    return s if len(s) >= 4 and set(s) - set("《》〈〉 　") else None

# ---------- compose ----------
def compose(query, audience):
    g = intent_guard(query)
    if g:
        return {"answer": g, "mode": "guard", "sources": [], "disclaimer": False, "hits": []}

    raw = retrieve(query, audience, CFG["top_k"])

    # Out-of-domain guard: CJK bigram coverage against the hit. Long colloquial questions
    # naturally dilute coverage, so the threshold relaxes with query length.
    qb = {t for t in terms(query) if len(t) == 2 and not t.isascii()}
    thr = 0.4 if len(qb) < 12 else (0.3 if len(qb) < 20 else 0.25)
    hits = [(s, r) for s, r in raw if s >= CFG["min_score"] and qb and len(qb & r.score_terms) / len(qb) >= thr]

    # Compliance questions ("is it legal to sell…") must not be killed by length dilution.
    if not hits and qb and re.search(r"违法|合法|合规|法律|泄露|风险|卖|授权|共享", query):
        hits = [(s, r) for s, r in raw if s >= CFG["min_score"] and len(qb & r.score_terms) / len(qb) >= 0.15]

    mode = "llm" if (BASE_URL and API_KEY and LLM_MODEL) else "retrieve"
    if not hits:
        return {"answer": "This question is outside the knowledge base (%s). Try rephrasing, or ask about a topic in scope." % CFG.get("domain_desc", CFG.get("domain")),
                "mode": mode, "sources": [], "disclaimer": False, "hits": []}

    used = [r for _, r in hits]
    text = None
    if mode == "llm":
        try:
            text = llm_generate(query, hits)
        except Exception as e:
            mode = "retrieve(degraded:%s)" % str(e)[:40]

    cited = list(used)
    if text is None:
        # Retrieval mode stitching: only the top QA answer goes into the body verbatim.
        # Stacking the 2nd/3rd QA answers was the main source of off-topic noise.
        qas = [r for _, r in hits if r.kind == "qa"]
        cards = [r for _, r in hits if r.kind == "card"][:3]
        parts, cited = [], []
        if qas:
            parts.append(qas[0].answer.strip())
            cited.append(qas[0])
        kn, seen = [], set()
        for r in qas[1:] + cards:
            t = (r.title or "").strip()
            if t and t not in seen:
                seen.add(t)
                kn.append(r)
        if kn:
            items = []
            for r in kn:
                cs = _clean_src(r.src)
                items.append("%s（%s）" % (r.title, cs) if cs else r.title)
                cited.append(r)
            parts.append("相关知识点：" + "；".join(items))
        text = "\n\n".join(parts) if parts else "\n\n".join((r.answer or r.title) for r in used[:3])

    srcs = []
    for r in cited:
        cs = _clean_src(r.src)
        if cs and cs not in srcs:
            srcs.append(cs)

    compliance = any((r.flags or {}).get("compliance") for r in used)
    opinion = any((r.flags or {}).get("opinion") for r in used)
    # Deterministic override: a legal-characterisation question always carries the disclaimer,
    # whatever the retrieval produced.
    if re.search(r"违法|合法|法律|违规|判.*刑|犯罪|犯法|能(不能|否)(卖|买|交易|共享)|卖给.{0,12}(公司|保险|机构|企业)|合规吗", query):
        compliance = True
    if compliance and DISCLAIMER and DISCLAIMER not in text:
        text = text + "\n\n" + DISCLAIMER

    return {"answer": text, "mode": mode, "sources": srcs,
            "compliance": compliance, "opinion": opinion,
            "hits": [{"kind": r.kind, "title": r.title, "score": round(s, 2), "vis": r.vis} for s, r in hits]}

# ---------- HTTP ----------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        if u.path == "/api/health":
            return self._json(200, {"status": "ok", "mode": "llm" if (BASE_URL and API_KEY and LLM_MODEL) else "retrieve",
                                    "records": N, "cards": len(CARDS), "qa": len(QAS), "entities": len(ENTITIES)})
        if u.path == "/api/ask":
            q = unquote(qs.get("q", [""])[0]).strip()
            if not q:
                return self._json(400, {"error": "missing parameter q"})
            token = qs.get("token", [""])[0] or self.headers.get("X-Internal-Token", "")
            audience = "internal" if (token and token == CFG["internal_token"]) else "public"
            out = compose(q, audience)
            out["audience"] = audience
            return self._json(200, out)
        if u.path == "/api/entity":
            name = unquote(qs.get("name", [""])[0]).strip().lower()
            e = ENT_BY_NAME.get(name)
            if not e:
                return self._json(404, {"error": "entity not found"})
            return self._json(200, {"name": e["name"], "type": e["type"], "aliases": e.get("aliases", []),
                                    "kb_refs": {k: len(v) for k, v in (e.get("kb_refs") or {}).items()},
                                    "summary": e.get("summary", "")})
        return self._json(404, {"error": "not found"})

def main():
    port = int(os.environ.get("PORT") or CFG["port"])
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    srv = ThreadingHTTPServer((host, port), Handler)
    print("QA service: http://127.0.0.1:%d  (mode: %s)" % (CFG["port"], "llm" if (BASE_URL and API_KEY and LLM_MODEL) else "retrieve"))
    print("internal token: %s" % CFG["internal_token"])
    print("try: /api/ask?q=%s" % urllib.parse.quote("数据资产入表有哪些模式"))
    srv.serve_forever()

if __name__ == "__main__":
    main()
