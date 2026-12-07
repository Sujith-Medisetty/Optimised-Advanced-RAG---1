"""Answers graded by a person, so that the judge can be checked against them.

`export_html` writes one self-contained page (no network, nothing leaves the machine): each answer with the question and
the points a good answer covers; the person presses Pass, Fail or Unsure; the page saves as they go and downloads a
labels file at the end. The judge's own verdicts are never shown on the page, so the grading is blind."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from typing import Any

from rag.eval.questions import EvalQuestion
from rag.eval.results import AnswerRecord


def pick_for_labelling(candidates: Sequence[tuple[str, AnswerRecord]], n: int) -> list[tuple[str, AnswerRecord]]:
    """About `n` answers spread over as many different questions as possible (run id, record). Deterministic."""
    by_q: dict[str, list[tuple[str, AnswerRecord]]] = {}
    for run_id, r in sorted(candidates, key=lambda c: (c[1].qid, c[0], c[1].repeat)):
        by_q.setdefault(r.qid, []).append((run_id, r))
    out: list[tuple[str, AnswerRecord]] = []
    round_no = 0
    while len(out) < n and any(by_q.values()):
        for i, q in enumerate(sorted(by_q)):
            pool = by_q[q]
            if pool and len(out) < n:
                out.append(pool.pop((i * 7 + round_no * 3) % len(pool)))
        round_no += 1
    return out


def export_html(items: Sequence[tuple[str, AnswerRecord]], questions: dict[str, EvalQuestion]) -> str:
    data: list[dict[str, Any]] = []
    for run_id, r in items:
        q = questions[r.qid]
        data.append({"run": run_id, "qid": r.qid, "repeat": r.repeat, "question": q.question,
                     "rubric": list(q.rubric), "mistakes": list(q.mistakes), "needed": q.needed or len(q.rubric),
                     "answer": r.answer, "sources": [f"[{s.get('n', '?')}] {s.get('snippet', '')}" for s in r.sources]})
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return _PAGE.replace("__DATA__", blob).replace("__TITLE__", html.escape("Grade these answers"))


def parse_labels(raw: str) -> list[dict[str, Any]]:
    rows = json.loads(raw)
    out = []
    for r in rows:
        label = str(r.get("label", "")).lower()
        if label in ("pass", "fail", "unsure"):
            out.append({"run": str(r["run"]), "qid": str(r["qid"]), "repeat": int(r["repeat"]), "label": label,
                        "note": str(r.get("note", ""))[:500]})
    return out


_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:860px;margin:0 auto;padding:20px;color:#1b1b1f;background:#fafafa}
h1{font-size:1.3rem}.bar{position:sticky;top:0;background:#fafafa;padding:8px 0;border-bottom:1px solid #ddd;z-index:2}
.card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:16px;margin:16px 0}
.q{font-weight:600;font-size:1.05rem}.rub{background:#f1f6ff;border-radius:8px;padding:8px 14px;margin:10px 0}
.rub b{display:block;margin-bottom:2px}.ans{white-space:pre-wrap;border-left:3px solid #999;padding:6px 12px;margin:10px 0}
button{font:inherit;padding:7px 18px;border-radius:8px;border:1px solid #888;background:#fff;cursor:pointer;margin-right:8px}
button.on.pass{background:#1f8a4c;color:#fff;border-color:#1f8a4c}button.on.fail{background:#c0392b;color:#fff;border-color:#c0392b}
button.on.unsure{background:#888;color:#fff}textarea{width:100%;font:inherit;margin-top:8px;border:1px solid #ccc;border-radius:6px}
details{margin-top:8px;color:#555}.dl{background:#1b1b1f;color:#fff;border-color:#1b1b1f}
</style></head><body><div class="bar"><h1>__TITLE__</h1>
<span id="count"></span> <button class="dl" onclick="save()">Download my grades</button></div>
<p>For each answer: does it cover the points a good answer needs, without making the listed mistakes? Pass = yes
(at least the number of points shown, and no mistake). Fail = no. Unsure = you cannot tell. Your grades are saved in this
browser as you go; press Download at the end and send me the file.</p><div id="list"></div>
<script>const DATA=__DATA__;const KEY="eval-labels-v1";let L=JSON.parse(localStorage.getItem(KEY)||"{}");
const id=d=>d.run+"|"+d.qid+"|"+d.repeat;
function esc(t){const e=document.createElement("div");e.textContent=t;return e.innerHTML}
function draw(){document.getElementById("list").innerHTML=DATA.map((d,i)=>{const k=id(d),c=L[k]||{};
return `<div class="card"><div>${i+1} of ${DATA.length}</div><div class="q">${esc(d.question)}</div>
<div class="rub"><b>A good answer covers at least ${d.needed} of these:</b>${d.rubric.map(r=>"&bull; "+esc(r)).join("<br>")}
${d.mistakes.length?"<b style='margin-top:6px'>It must NOT:</b>"+d.mistakes.map(r=>"&bull; "+esc(r)).join("<br>"):""}</div>
<div class="ans">${esc(d.answer)}</div>
${d.sources.length?"<details><summary>Sources the answer cited</summary>"+d.sources.map(s=>"<p>"+esc(s)+"</p>").join("")+"</details>":""}
<div style="margin-top:10px">${["pass","fail","unsure"].map(l=>`<button class="${l} ${c.label===l?"on":""}" onclick="setL(${i},'${l}')">${l[0].toUpperCase()+l.slice(1)}</button>`).join("")}</div>
<textarea rows="1" placeholder="Optional note" oninput="setN(${i},this.value)">${esc(c.note||"")}</textarea></div>`}).join("");
document.getElementById("count").textContent=Object.values(L).filter(x=>x.label).length+" of "+DATA.length+" graded"}
function setL(i,l){const k=id(DATA[i]);L[k]={...(L[k]||{}),label:l};localStorage.setItem(KEY,JSON.stringify(L));draw()}
function setN(i,n){const k=id(DATA[i]);L[k]={...(L[k]||{}),note:n};localStorage.setItem(KEY,JSON.stringify(L))}
function save(){const out=DATA.filter(d=>L[id(d)]&&L[id(d)].label).map(d=>({run:d.run,qid:d.qid,repeat:d.repeat,label:L[id(d)].label,note:L[id(d)].note||""}));
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));a.download="my-grades.json";a.click()}
draw();</script></body></html>"""
