import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunker import chunk_document
from rag.loader import TextBlock, load_blocks
from rag.retriever import BM25, HybridRetriever, tokenize


class TokenizeTest(unittest.TestCase):
    def test_chinese_bigram(self):
        self.assertEqual(tokenize("数据安全"), ["数据", "据安", "安全"])

    def test_mixed_text(self):
        tokens = tokenize("罚款5000元")
        self.assertIn("5000", tokens)
        self.assertIn("罚款", tokens)


class BM25Test(unittest.TestCase):
    def test_relevant_doc_ranks_first(self):
        corpus = [
            "生成式人工智能服务提供者应当对生成内容进行标识",
            "算法推荐服务提供者应当公示算法基本原理",
            "数据安全法规定重要数据出境需要安全评估",
        ]
        bm25 = BM25([tokenize(text) for text in corpus])
        scores = bm25.scores("生成内容如何标识")
        self.assertEqual(int(scores.argmax()), 0)


class ChunkerTest(unittest.TestCase):
    def test_chunk_size_and_label(self):
        text = "\n\n".join(
            [
                "第一章 总则",
                "第一条 为了规范管理，制定本办法。",
                "第二条 本办法适用于境内服务。",
                "第三条 提供服务应当遵守法律法规。",
            ]
        )
        chunks = chunk_document("demo.txt", "demo", [TextBlock(text)], size=40, overlap=10)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 60)
        self.assertTrue(chunks[0].label.startswith("第"))

    def test_overlap_keeps_context(self):
        text = "\n\n".join([f"第{i}条 " + "这是一段用于测试切分的文字。" * 2 for i in range(1, 8)])
        chunks = chunk_document("demo.txt", "demo", [TextBlock(text)], size=60, overlap=20)
        self.assertGreater(len(chunks), 1)
        tail = chunks[0].text[-15:]
        self.assertIn(tail[:8], chunks[1].text)


class RetrieverTest(unittest.TestCase):
    def test_keyword_only_search(self):
        from rag.chunker import Chunk

        texts = [
            "算法推荐服务提供者应当在提供服务之日起十个工作日内办理备案",
            "个人信息处理者处理敏感个人信息应当取得单独同意",
        ]
        chunks = [Chunk(f"d::{i}", "d", "d", i, None, "", "", text) for i, text in enumerate(texts)]
        retriever = HybridRetriever(chunks, embeddings=None)
        hits = retriever.search("备案要几个工作日", top_k=2)
        self.assertEqual(hits[0]["chunk"].text, texts[0])
        self.assertFalse(retriever.use_vector)


class LoaderTest(unittest.TestCase):
    def test_gbk_text_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gbk.txt"
            path.write_bytes("中文乱码测试".encode("gb18030"))
            blocks = load_blocks(path)
            self.assertEqual(blocks[0].text, "中文乱码测试")

    def test_unsupported_suffix(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.xlsx"
            path.write_text("x")
            with self.assertRaises(ValueError):
                load_blocks(path)


if __name__ == "__main__":
    unittest.main()
