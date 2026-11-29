from __future__ import annotations

import re
import threading

from . import config
from .retriever import tokenize

SYSTEM_PROMPT = """你是一个严谨的文档问答助手，只能依据用户提供的【资料】回答问题。

规则：
1. 只使用【资料】里的信息，不要使用资料以外的知识，不要推测，不要编造数字、日期或机构名称。
2. 每个结论后面用方括号标注依据编号，例如 [1]；只能标注资料里真实存在的编号。
3. 如果【资料】里找不到答案，就回答“资料中没有提到相关内容”，不要猜，也不要引用无关条文。
4. 用中文回答，先给结论，再补充必要细节，总长度控制在 200 字以内。"""

FEW_SHOT_USER = """【资料】
[1] 《示例公司考勤办法》第五条
员工每日九点上班，十八点下班。

【问题】员工几点上班？"""

FEW_SHOT_ASSISTANT = "根据《示例公司考勤办法》第五条，员工每日九点上班 [1]。"

DIRECT_SYSTEM_PROMPT = "你是一个中文问答助手。请直接回答问题，控制在 100 字以内。"


def build_direct_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def build_messages(question: str, contexts: list[dict]) -> list[dict]:
    blocks = []
    for ctx in contexts:
        header = f"[{ctx['n']}] 《{ctx['doc_name']}》{ctx['label']}"
        if ctx.get("page"):
            header += f"（第 {ctx['page']} 页）"
        blocks.append(f"{header}\n{ctx['text']}")
    user = (
        "【资料】\n"
        + "\n\n".join(blocks)
        + f"\n\n【问题】{question}"
        + "\n\n请只依据资料作答，结论后面用 [编号] 标注出处；资料里没有就直接说“资料中没有提到相关内容”。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": FEW_SHOT_USER},
        {"role": "assistant", "content": FEW_SHOT_ASSISTANT},
        {"role": "user", "content": user},
    ]


class LocalGenerator:
    name = "local"

    def __init__(self, model_path, max_new_tokens: int):
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.tokenizer = None
        self.error: str | None = None
        self._lock = threading.Lock()
        try:
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            self.device = "cpu"

    @property
    def model_label(self) -> str:
        return f"{self.model_path.name}（{self.device}）"

    def load(self) -> bool:
        if self.model is not None:
            return True
        with self._lock:
            if self.model is not None:
                return True
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if self.device == "cuda" else torch.bfloat16
                self.tokenizer = AutoTokenizer.from_pretrained(
                    str(self.model_path), local_files_only=True
                )
                self.model = (
                    AutoModelForCausalLM.from_pretrained(
                        str(self.model_path), dtype=dtype, local_files_only=True
                    )
                    .to(self.device)
                    .eval()
                )
                self.torch = torch
                self.error = None
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                self.model = None
            return self.model is not None

    def generate(self, question: str, contexts: list[dict]) -> str:
        return self._chat(build_messages(question, contexts))

    def generate_direct(self, question: str) -> str:
        return self._chat(build_direct_messages(question))

    def _chat(self, messages: list[dict]) -> str:
        if not self.load():
            raise RuntimeError(f"本地模型加载失败：{self.error}")
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        prompt_len = inputs["input_ids"].shape[1]
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True).strip()


class OpenAIGenerator:

    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, max_new_tokens: int):
        self.base_url = base_url
        self.api_key = api_key
        self.model_name = model
        self.max_new_tokens = max_new_tokens

    @property
    def model_label(self) -> str:
        return self.model_name

    def generate(self, question: str, contexts: list[dict]) -> str:
        return self._chat(build_messages(question, contexts))

    def generate_direct(self, question: str) -> str:
        return self._chat(build_direct_messages(question))

    def _chat(self, messages: list[dict]) -> str:
        import requests

        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model_name,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": self.max_new_tokens,
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


class ExtractiveGenerator:

    name = "extractive"

    @property
    def model_label(self) -> str:
        return "无需模型（抽取式兜底）"

    def generate(self, question: str, contexts: list[dict]) -> str:
        query_tokens = set(tokenize(question))
        if not query_tokens:
            return "请先输入一个更具体的问题。"

        candidates: list[tuple[float, int, str]] = []
        for ctx in contexts:
            for sentence in re.split(r"(?<=[。！？；])|\n", ctx["text"]):
                sentence = sentence.strip()
                if len(sentence) < 8:
                    continue
                sentence_tokens = set(tokenize(sentence))
                overlap = len(query_tokens & sentence_tokens) / len(query_tokens)
                if overlap > 0:
                    candidates.append((overlap, ctx["n"], sentence))

        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates:
            return "资料中没有提到相关内容。"
        picked = candidates[:3]
        return "根据资料：" + "".join(f"{text} [{n}]" for _, n, text in picked)


def create_generator():
    backend = config.LLM_BACKEND
    if backend == "auto":
        if config.OPENAI_API_KEY:
            backend = "openai"
        elif (config.LOCAL_MODEL_PATH / "config.json").exists():
            backend = "local"
        else:
            backend = "extractive"

    if backend == "openai":
        return OpenAIGenerator(
            config.OPENAI_BASE_URL,
            config.OPENAI_API_KEY,
            config.OPENAI_MODEL,
            config.MAX_NEW_TOKENS,
        )
    if backend == "local":
        return LocalGenerator(config.LOCAL_MODEL_PATH, config.MAX_NEW_TOKENS)
    return ExtractiveGenerator()
