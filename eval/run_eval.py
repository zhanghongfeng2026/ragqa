from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.engine import DocQAEngine

QUESTIONS = Path(__file__).resolve().parent / "questions.json"
REPORT_MD = Path(__file__).resolve().parent / "report.md"
REPORT_JSON = Path(__file__).resolve().parent / "report.json"
BASELINE_MD = Path(__file__).resolve().parent / "report_baseline.md"
BASELINE_JSON = Path(__file__).resolve().parent / "report_baseline.json"

PUNCTUATION = re.compile(r"[\s，。、；：！？,.;:!?（）()《》〈〉“”\"'·—\-]+")
REFUSE_MARKERS = (
    "没有提到",
    "未提及",
    "没有相关",
    "无法回答",
    "没有规定",
    "并未提到",
    "资料中不包含",
    "没有明确",
    "无法确定",
    "无法统计",
    "不确定",
    "不能确定",
)


def normalize(text: str) -> str:
    return PUNCTUATION.sub("", text or "")


def expected_hits(answer: str, groups: list[list[str]]) -> int:
    norm = normalize(answer)
    return sum(1 for group in groups if any(normalize(word) in norm for word in group))


def judge(item: dict, result: dict) -> tuple[bool, int, str]:
    answer = result["answer"]
    if item["type"] == "refuse":
        ok = any(marker in answer for marker in REFUSE_MARKERS)
        return ok, 0, "拒答" if ok else "编造/未拒答"
    hits = expected_hits(answer, item["expected"])
    ok = hits >= item["min_hits"]
    return ok, hits, f"命中 {hits}/{len(item['expected'])}"


def retrieval_hit(item: dict, result: dict) -> bool | None:
    evidence = item.get("evidence") or ""
    if not evidence:
        return None
    return any(evidence in citation["text"] for citation in result["citations"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", nargs="*", type=int, help="只跑指定题号")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题")
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="对照组：不给资料，让模型凭自己的知识回答（用来对比 RAG 的效果）",
    )
    args = parser.parse_args()

    payload = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    items = payload["questions"]
    if args.id:
        items = [item for item in items if item["id"] in args.id]
    if args.limit:
        items = items[: args.limit]

    engine = DocQAEngine()
    print("准备索引和模型……")
    engine.ensure_index()
    print(
        f"文档 {len(engine.docs)} 份，片段 {len(engine.chunks)} 个，"
        f"后端 {engine.generator.name}（{engine.generator.model_label}）"
        f"{'，对照组模式：不给资料' if args.baseline else ''}\n"
    )

    records = []
    started_all = time.perf_counter()
    for order, item in enumerate(items, start=1):
        started = time.perf_counter()
        if args.baseline:
            try:
                answer = engine.generator.generate_direct(item["question"])
                result = {"answer": answer, "citations": [], "timings": {}}
                error = None
            except Exception as exc:
                result = {"answer": f"<报错：{exc}>", "citations": [], "timings": {}}
                error = str(exc)
        else:
            try:
                result = engine.ask(item["question"])
                error = None
            except Exception as exc:
                result = {"answer": f"<报错：{exc}>", "citations": [], "timings": {}}
                error = str(exc)
        elapsed = time.perf_counter() - started
        ok, hits, detail = judge(item, result)
        found = None if args.baseline else retrieval_hit(item, result)
        records.append(
            {
                "id": item["id"],
                "type": item["type"],
                "doc": item["doc"],
                "question": item["question"],
                "answer": result["answer"],
                "correct": ok,
                "detail": detail,
                "keyword_hits": hits,
                "expected_total": len(item["expected"]),
                "retrieval_hit": found,
                "seconds": round(elapsed, 1),
                "citations": [
                    {"n": c["n"], "doc": c["doc_name"], "label": c["label"], "used": c["used"]}
                    for c in result["citations"]
                ],
                "error": error,
            }
        )
        mark = "✓" if ok else "✗"
        print(
            f"[{order}/{len(items)}] {mark} #{item['id']} {detail}  "
            f"检索{'命中' if found else ('未命中' if found is False else '-')}  "
            f"{elapsed:.1f}s  {item['question'][:36]}"
        )
    total_seconds = time.perf_counter() - started_all
    answerable = [r for r in records if r["type"] != "refuse"]
    refuse = [r for r in records if r["type"] == "refuse"]
    correct = sum(r["correct"] for r in records)
    retrieval_checked = [r for r in records if r["retrieval_hit"] is not None]
    retrieval_ok = sum(1 for r in retrieval_checked if r["retrieval_hit"])

    summary = {
        "backend": engine.generator.name,
        "model": engine.generator.model_label,
        "docs": len(engine.docs),
        "chunks": len(engine.chunks),
        "questions": len(records),
        "correct": correct,
        "accuracy": round(correct / len(records) * 100, 1) if records else 0.0,
        "answerable_accuracy": (
            round(sum(r["correct"] for r in answerable) / len(answerable) * 100, 1)
            if answerable
            else 0.0
        ),
        "refuse_accuracy": (
            round(sum(r["correct"] for r in refuse) / len(refuse) * 100, 1) if refuse else 0.0
        ),
        "retrieval_hit_rate": (
            round(retrieval_ok / len(retrieval_checked) * 100, 1) if retrieval_checked else 0.0
        ),
        "avg_seconds": (
            round(sum(r["seconds"] for r in records) / len(records), 1) if records else 0
        ),
        "total_seconds": round(total_seconds, 1),
    }

    print("\n" + "=" * 56)
    print(
        f"总题数 {summary['questions']}，答对 {summary['correct']}，"
        f"总答对率 {summary['accuracy']}%"
    )
    print(
        f"可回答题答对率 {summary['answerable_accuracy']}%"
        f"（{sum(r['correct'] for r in answerable)}/{len(answerable)}）"
    )
    print(
        f"拒答题正确率 {summary['refuse_accuracy']}%（{sum(r['correct'] for r in refuse)}/{len(refuse)}）"
    )
    if not args.baseline:
        print(f"检索命中率 {summary['retrieval_hit_rate']}%（证据是否出现在检索结果里）")
    print(f"平均每题 {summary['avg_seconds']}s，总耗时 {summary['total_seconds']}s")
    print("=" * 56)

    write_reports(summary, records, baseline=args.baseline)
    if args.baseline:
        print(f"\n详细结果已写入：{BASELINE_MD.name} / {BASELINE_JSON.name}")
    else:
        print(f"\n详细结果已写入：{REPORT_MD.name} / {REPORT_JSON.name}")
    return 0


def write_reports(summary: dict, records: list[dict], baseline: bool = False) -> None:
    md_path = BASELINE_MD if baseline else REPORT_MD
    json_path = BASELINE_JSON if baseline else REPORT_JSON
    json_path.write_text(
        json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    title = (
        "评测结果（对照组：不给资料，模型凭自己的知识回答）" if baseline else "评测结果（RAGQA）"
    )
    lines = [
        f"# {title}",
        "",
        f"- 后端：{summary['backend']}（{summary['model']}）",
        f"- 文档 {summary['docs']} 份，切分为 {summary['chunks']} 个片段",
        f"- 题量 {summary['questions']}，**总答对率 {summary['accuracy']}%**",
        f"- 可回答题答对率 {summary['answerable_accuracy']}%，"
        f"拒答题正确率 {summary['refuse_accuracy']}%",
    ]
    if not baseline:
        lines.append(
            f"- 检索命中率 {summary['retrieval_hit_rate']}%，平均每题 {summary['avg_seconds']}s"
        )
    lines += [
        "",
        "| # | 类型 | 结果 | 判分 | 检索命中 | 耗时 | 问题 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in records:
        found = record["retrieval_hit"]
        lines.append(
            f"| {record['id']} | {record['type']} | {'✓' if record['correct'] else '✗'} | "
            f"{record['detail']} | {'-' if found is None else ('是' if found else '否')} | "
            f"{record['seconds']}s | {record['question']} |"
        )
    lines += ["", "## 逐题回答", ""]
    for record in records:
        lines += [f"### {record['id']}. {record['question']}", "", f"> {record['answer']}", ""]
        if record["citations"]:
            sources = (
                "、".join(
                    f"[{c['n']}]《{c['doc']}》{c['label']}"
                    for c in record["citations"]
                    if c["used"]
                )
                or "（模型未标注引用）"
            )
            lines += [f"引用：{sources}", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
