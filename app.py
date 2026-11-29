from __future__ import annotations

import sys
import threading
import webbrowser
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from rag import config
from rag.engine import DocQAEngine

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

engine = DocQAEngine()

SAMPLE_QUESTIONS = [
    "生成式人工智能服务提供者需要履行哪些义务？",
    "算法推荐服务的备案信息发生变更，要在几个工作日内办理？",
    "算法推荐服务提供者向未成年人提供服务时不得做什么？",
    "人工智能公司的注册资本最低要求是多少？",
]


@app.get("/")
def index():
    return render_template("index.html", samples=SAMPLE_QUESTIONS)


@app.get("/api/status")
def status():
    return jsonify(engine.status())


@app.post("/api/ask")
def ask():
    payload = request.get_json(silent=True) or {}
    question = payload.get("question", "")
    top_k = payload.get("top_k")
    try:
        result = engine.ask(question, top_k=int(top_k) if top_k else None)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
    return jsonify(result)


@app.post("/api/upload")
def upload():
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "没有收到文件"}), 400
    suffix = Path(file.filename).suffix.lower()
    if suffix not in config.SUPPORTED_SUFFIXES:
        return jsonify({"error": f"暂不支持 {suffix}，请上传 txt / md / pdf / docx"}), 400
    temp_path = config.DATA_DIR / f".upload{suffix}"
    file.save(temp_path)
    try:
        result = engine.add_document(temp_path)
    except Exception as exc:
        return jsonify({"error": f"导入失败：{exc}"}), 500
    finally:
        temp_path.unlink(missing_ok=True)
    return jsonify(result)


@app.delete("/api/documents/<path:file_name>")
def delete_document(file_name: str):
    try:
        result = engine.delete_document(file_name)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result)


def _warm_up() -> None:
    try:
        engine.warm_up()
    except Exception as exc:
        engine.state["error"] = f"启动预热失败：{exc}"


if __name__ == "__main__":
    threading.Thread(target=_warm_up, daemon=True).start()
    url = f"http://{config.HOST}:{config.PORT}"
    print(f"\nRAGQA 已启动：{url}\n按 Ctrl+C 停止。\n")
    if "--no-browser" not in sys.argv:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True)
