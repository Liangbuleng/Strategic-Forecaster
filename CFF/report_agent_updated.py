from __future__ import annotations

import logging
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from typing import Optional, Union
import torch

logging.basicConfig(format="%(levelname)s | %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

CACHE_DIR = "../cache" # 默认缓存目录
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct" # 根据你的环境改
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

QDRANT_URL = "http://127.0.0.1:6333"
QDRANT_COLLECTION = "industry_knowledge"
TOP_K = 8
USE_MMR = True

import re
import json
import argparse
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
# === PDF 输出相关：可选依赖，自动降级 ===
import subprocess
import shutil
from pathlib import Path

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from domain_config import get_domain_config, resolve_project_path

DOMAIN = get_domain_config()

try:
    import markdown2  # 轻量 Markdown -> HTML
    _HAS_MD2 = True
except Exception:
    _HAS_MD2 = False

# 可选：如果已安装 wkhtmltopdf + pdfkit，则优先用它（最稳定渲染）
try:
    import pdfkit  # 需要系统有 wkhtmltopdf 可执行文件
    _HAS_PDFKIT = shutil.which("wkhtmltopdf") is not None
except Exception:
    _HAS_PDFKIT = False

# 纯 Python 兜底（不完美，但无外部依赖）
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas as _rl_canvas
    from reportlab.lib.utils import ImageReader
    from PIL import Image
    _HAS_REPORTLAB = True
except Exception:
    _HAS_REPORTLAB = False

from prompt_manager import format_prompt

# ===================== 全局常量与正则 =====================
THINK_LEAKAGE_PAT = re.compile(
    r"(我需要|我将|首先|接下来|现在我|让我们|思考|推理|Chain[- ]of[- ]Thought|Self[- ]Reflection)",
    re.I,
)

# ===================== 数据结构 =====================
@dataclass
class Evidence:
    sid: str
    text: str
    source: str
    url: str
    date: str
    score: float

# ===================== 工具函数 =====================
def ensure_dir(path: str):
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def read_support_files(industry: str, topic_type: str = None, support_dir: str | Path | None = None) -> str:
    support_dir = Path(support_dir or DOMAIN.support_dir)
    if not support_dir.is_absolute():
        support_dir = resolve_project_path(support_dir)
    if not support_dir.exists():
        return ""

    all_texts = []
    files = list(support_dir.glob("*.txt"))
    files.sort(key=lambda p: (industry.lower() not in p.name.lower(), p.name.lower()))

    for file in files:
        try:
            content = file.read_text(encoding="utf-8")
            all_texts.append(f"[Support:{file.name}] {content}")
        except Exception as e:
            print(f"读取文件 {file} 失败: {e}")

    return "\n\n".join(all_texts)


def safe_json_extract(s: str) -> dict:
    """
    优先从 ```json ... ``` 代码块里取；否则用括号配平提取**第一个**完整 JSON 对象。
    仍失败则抛出 ValueError 让上层做一次“仅 JSON”重试。
    """
    # 1) 优先尝试 ```json fenced code block
    m = re.search(r"```\\s*json\\s*(\\{[\\s\\S]*?\\})\\s*```", s, flags=re.I)
    if m:
        blob = m.group(1)
        try:
            return json.loads(blob)
        except json.JSONDecodeError:
            pass  # 继续走配平

    # 2) 括号配平：拿第一个 '{' 起，遇到 '}' 深度归 0 时截断
    i = s.find("{")
    if i != -1:
        depth = 0
        for j, ch in enumerate(s[i:], start=i):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blob = s[i:j+1]
                    try:
                        return json.loads(blob)
                    except json.JSONDecodeError:
                        break  # 让上层去重试

    raise ValueError("empty or unparsable JSON")


class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device)
        # bge 系列需要 normalize_embeddings=True 以余弦相似度匹配
        self.normalize = True

    def encode(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=32, convert_to_numpy=True, normalize_embeddings=self.normalize
        )


def enforce_no_thinkleak(text: str) -> bool:
    return THINK_LEAKAGE_PAT.search(text) is None

# ===================== Query 扩展 =====================
def build_queries(topic: str, user_query: str, extras: List[str], limit: int = 12) -> List[str]:
    generic_terms = [
        "market size",
        "market growth",
        "demand forecast",
        "sales forecast",
        "industry trend",
        "supply chain",
        "competitive landscape",
        "price trend",
        "consumer demand",
    ]
    seeds = [user_query, topic, DOMAIN.industry, *DOMAIN.queries, *extras, *generic_terms]
    return list(dict.fromkeys([str(q).strip() for q in seeds if str(q).strip()]))[:limit]

# ===================== Qdrant 检索 =====================
def qdrant_search(
    client: QdrantClient,
    queries: List[str],
    collection_name: str,
    top_k: int,
    vector_name: Optional[str],
    use_mmr: bool,
    embedder: "Embedder",
) -> List[Any]:
    def _score(hit) -> float:
        # 兼容不同结构：hit.score 或字典
        if hasattr(hit, "score"):
            return float(getattr(hit, "score", 0.0) or 0.0)
        if isinstance(hit, dict):
            return float(hit.get("score", 0.0) or 0.0)
        return 0.0

    def _vector_of(hit, name: Optional[str]):
        v = getattr(hit, "vector", None)
        if isinstance(v, dict):
            # 命名多向量时优先取指定 name，否则取第一个
            if name and name in v:
                return v[name]
            return next(iter(v.values())) if v else None
        return v

    all_hits = []
    for q in queries:
        q_vec = embedder.encode([q])[0].tolist()
        query_vector = (vector_name, q_vec) if vector_name else q_vec
        r = client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
            with_vectors=True,
        )
        all_hits.extend(r)

    if not all_hits:
        return []

    uniq = []
    seen = set()
    for x in sorted(all_hits, key=lambda x: -_score(x)):
        payload = getattr(x, "payload", {}) or {}
        url = payload.get("url") or f"id:{getattr(x, 'id', 'NA')}"
        if url in seen:
            continue
        seen.add(url)
        uniq.append(x)

    if not use_mmr:
        return uniq[:top_k]

    # --------- 简易 MMR ---------
    import numpy as np

    vectors = []
    for x in uniq:
        v = _vector_of(x, vector_name)
        vectors.append(None if v is None else np.array(v, dtype=float))

    if sum(v is not None for v in vectors) < 2:
        return uniq[:top_k]

    selected = []
    selected_idx = set()
    candidates = list(range(len(uniq)))
    lam = 0.7

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
        return float(np.dot(a, b) / denom)

    while candidates and len(selected) < top_k:
        best_j, best_s = None, -1e9
        for j in candidates:
            rel = _score(uniq[j])
            div = 0.0
            vj = vectors[j]
            if vj is not None and selected_idx:
                for i in selected_idx:
                    vi = vectors[i]
                    if vi is not None:
                        div = max(div, cos_sim(vi, vj))
            mmr = lam * rel - (1 - lam) * div
            if mmr > best_s:
                best_s, best_j = mmr, j
        selected.append(uniq[best_j])
        selected_idx.add(best_j)
        candidates.remove(best_j)

    return selected


def retrieve_evidence(
    topic: str,
    user_query: str,
    client: QdrantClient,
    collection_name: str,
    top_k: int,
    vector_name: str,
    use_mmr: bool,
    extra_keywords: List[str],
    embedder: "Embedder",
) -> List[Evidence]:
    queries = build_queries(topic, user_query, extras=extra_keywords, limit=12)
    hits = qdrant_search(
        client, queries, collection_name, top_k, vector_name, use_mmr=use_mmr, embedder=embedder
    )
    evidences: List[Evidence] = []
    for i, h in enumerate(hits, 1):
        payload = getattr(h, "payload", {}) or {}
        evidences.append(
            Evidence(
                sid=f"S{i}",
                text=str(payload.get("text", ""))[:2000],
                source=str(payload.get("source", "unknown")),
                url=str(payload.get("url", "")),
                date=str(payload.get("date", "")),
                score=float(getattr(h, "score", 0.0)),
            )
        )
    return evidences


def build_context(evidences: List[Evidence], support_text: str = "") -> Tuple[str, str]:
    ctx_lines, bib_lines = [], []
    for ev in evidences:
        ctx_lines.append(f"[{ev.sid}] {ev.text}")
        ref = f"[{ev.sid}] {ev.source} | {ev.date} | {ev.url}".strip()
        bib_lines.append(ref)
    if support_text:
        ctx_lines.append(support_text)
    return "\n\n".join(ctx_lines), "\n".join(bib_lines)

# ===================== 模型封装 =====================
class LLM:
    def __init__(
        self,
        model_name: str,
        save_dir: str = "report_out",
        cache_dir: Optional[str] = None,
        device: Optional[str] = None,
        torch_dtype: Union[str, torch.dtype] = "auto",
        trust_remote_code: bool = True,
        use_device_map: bool = False,   # 模型大时可设 True
    ) -> None:
        """
        关键改进点：
        - 设备/精度：cuda 可用时自动 half，否则 float32（与片段1一致）
        - trust_remote_code：默认 True（与片段1一致）
        - 提供 generate()（与片段1一致），并使用 @torch.inference_mode
        - 仍保留三段式加载（本地→镜像→官方）
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = self._resolve_dtype(self.device, torch_dtype)
        self.trust_remote_code = trust_remote_code
        self.use_device_map = use_device_map
        self.cache_dir = cache_dir or (globals().get("CACHE_DIR", ".hf_cache"))

        # --- 3-stage loader ---
        self.tokenizer, self.model = self._load_model(model_name, self.cache_dir)

        # pad/eos 兜底，避免部分模型未设置 pad_token 的告警/错误
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 如果未使用 device_map，把模型移到目标设备（与片段1一致）
        if not self.use_device_map:
            self.model = self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------
    # Public inference
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
        top_p: float = 0.9,
        do_sample: bool = True,
        eos_token_id: Optional[int] = None,
    ) -> str:
        """
        与片段1一致的简洁推理接口：把 inputs 放到正确设备，控制采样参数，
        并在返回时去掉可能的“回显”前缀。
        """
        eos_id = (
            eos_token_id
            if eos_token_id is not None
            else (self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else None)
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if not self.use_device_map:  # 使用单设备时需要把输入也放到同一设备
            inputs = inputs.to(self.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
            eos_token_id=eos_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        return text[len(prompt):].strip() if text.startswith(prompt) else text

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _resolve_dtype(self, device: str, torch_dtype: Union[str, torch.dtype]) -> torch.dtype:
        if isinstance(torch_dtype, torch.dtype):
            return torch_dtype
        # 与片段1保持一致的“auto”策略：cuda→fp16，否则fp32
        if torch_dtype == "auto":
            return torch.float16 if device == "cuda" else torch.float32
        # 允许字符串别名
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        return mapping.get(str(torch_dtype).lower(), torch.float32)

    def _from_pretrained(self, name: str, cache: str, local_only: bool = False):
        """统一的 from_pretrained 封装，便于切换 device_map / dtype / trust_remote_code。"""
        kw = dict(
            cache_dir=cache,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=self.dtype,
        )
        if local_only:
            kw["local_files_only"] = True

        # 二选一：单设备 或 accelerate 的自动切设备
        if self.use_device_map:
            kw["device_map"] = "auto"

        tok = AutoTokenizer.from_pretrained(name, **{k: v for k, v in kw.items() if k != "torch_dtype"})
        mdl = AutoModelForCausalLM.from_pretrained(name, **kw)
        return tok, mdl

    def _load_model(self, name: str, cache: str) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
        """Try local • mirror • official three-stage loading（保留你原有策略，但引入 dtype/device/trust）。"""
        original_endpoint = os.environ.get("HF_ENDPOINT", None)

        # 1) local cache only
        try:
            tok, mdl = self._from_pretrained(name, cache, local_only=True)
            logger.info("✅ 本地缓存命中，模型已加载：%s", name)
            return tok, mdl
        except Exception as e_local:
            logger.warning("⚠️ 本地缓存缺失：%s", e_local)

        # 2) try mirror endpoint
        try:
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            tok, mdl = self._from_pretrained(name, cache, local_only=False)
            logger.info("⬇️  已通过 hf-mirror.com 成功下载模型：%s", name)
            return tok, mdl
        except Exception as e_mirror:
            logger.warning("⚠️ 镜像下载失败：%s", e_mirror)

        # 3) fallback to official
        try:
            if original_endpoint is not None:
                os.environ["HF_ENDPOINT"] = original_endpoint
            else:
                os.environ.pop("HF_ENDPOINT", None)
            tok, mdl = self._from_pretrained(name, cache, local_only=False)
            logger.info("⬇️  已通过 huggingface.co 下载模型：%s", name)
            return tok, mdl
        finally:
            # 恢复现场，避免影响进程中其它 HF 调用
            if original_endpoint is not None:
                os.environ["HF_ENDPOINT"] = original_endpoint
            else:
                os.environ.pop("HF_ENDPOINT", None)

# ===================== 两步生成 =====================
def step_five_forces(
    industry: str,
    topic: str,
    client: QdrantClient,
    llm: LLM,
    collection_name: str,
    top_k: int,
    vector_name: str,
    use_mmr: bool,
    extra_keywords: List[str],
    max_new_tokens: int,
    temperature: float,
    embedder: "Embedder",
    support_dir: str | Path | None = None,
) -> Tuple[Dict[str, Any], List[Evidence], str]:
    evidences = retrieve_evidence(
        topic=topic,
        user_query=f"{industry} five forces analysis",
        client=client,
        collection_name=collection_name,
        top_k=top_k,
        vector_name=vector_name,
        use_mmr=use_mmr,
        extra_keywords=extra_keywords,
        embedder=embedder,
    )
    support_text = read_support_files(industry, "five_forces", support_dir=support_dir)
    context, refs = build_context(evidences, support_text)
    prompt = format_prompt(
        agent_name="report_agent",
        prompt_name="five_forces",
        industry=industry,
        context=context
    )
    out = llm.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature)
    if not enforce_no_thinkleak(out):
        out = llm.generate("严格禁止展示思考过程。只给 JSON。\n" + prompt, max_new_tokens=max_new_tokens, temperature=temperature)
    data = safe_json_extract(out)
    return data, evidences, refs


def step_market_deep(
        industry: str,
        topic: str,
        client,
        llm,
        collection_name: str,
        top_k: int,
        vector_name: str,
        use_mmr: bool,
        extra_keywords: list,
        max_new_tokens: int,
        temperature: float,
        embedder,
        support_dir: str | Path | None = None,
) -> tuple:
    """增强版市场深度分析，提供更丰富、更有数据支持的内容"""

    # 1. 扩大关键词范围，获取更多相关证据
    enhanced_keywords = extra_keywords + [
        "market size", "CAGR", "growth rate", "market share",
        "leading companies", "regional breakdown", "segment analysis",
        "market forecast", "industry trends", "technological advances",
        "competitive landscape", "market drivers", "market restraints",
        "市场规模", "复合增长率", "市场份额", "领先企业",
        "区域分布", "细分市场", "市场预测", "行业趋势"
    ]

    # 2. 增加检索数量，确保有足够证据
    enhanced_top_k = max(top_k * 2, 12)  # 至少检索12条证据

    # 3. 多角度检索
    queries = [
        f"{industry} market size revenue",
        f"{industry} market growth forecast",
        f"{industry} segment analysis",
        f"{industry} regional market share",
        f"{industry} competitive landscape",
        f"{industry} technology trends",
        f"{industry} market drivers",
        f"{topic} market deep analysis"
    ]

    all_evidences = []
    # 从多个角度检索证据
    for query in queries:
        evidences = retrieve_evidence(
            topic=topic,
            user_query=query,
            client=client,
            collection_name=collection_name,
            top_k=enhanced_top_k // len(queries),
            vector_name=vector_name,
            use_mmr=use_mmr,
            extra_keywords=enhanced_keywords,
            embedder=embedder,
        )
        all_evidences.extend(evidences)

    # 去重
    unique_evidences = []
    seen_urls = set()
    for ev in all_evidences:
        if ev.url not in seen_urls:
            seen_urls.add(ev.url)
            unique_evidences.append(ev)

    # 限制总数并重新编号
    evidences = unique_evidences[:enhanced_top_k]
    for i, ev in enumerate(evidences):
        ev.sid = f"S{i + 1}"
    support_text = read_support_files(industry, "market_deep", support_dir=support_dir)
    context, refs = build_context(evidences, support_text)

    # 4. 使用更强的提示模板，要求具体数据和深入分析
    enhanced_prompt = format_prompt(
        agent_name="report_agent",
        prompt_name="market_deep",
        industry=industry,
        context=context
    )
    # 生成分析
    out = llm.generate(enhanced_prompt, max_new_tokens=max_new_tokens, temperature=temperature)
    if not enforce_no_thinkleak(out):
        out = llm.generate("严格禁止展示思考过程。只给JSON。\n" + enhanced_prompt,
                           max_new_tokens=max_new_tokens, temperature=temperature)

    # 处理JSON输出
    try:
        data = safe_json_extract(out)
    except ValueError:
        # 如果提取失败，尝试让模型重新生成纯JSON
        json_prompt = f"请将以下市场分析转换为纯JSON格式，去除所有非JSON元素。分析内容：\n{out}"
        json_out = llm.generate(json_prompt, max_new_tokens=max_new_tokens, temperature=0.1)
        data = safe_json_extract(json_out)

    return data, evidences, refs

# ===================== 报告编排 =====================
def _strip_cites(s: str) -> str:
    if not s:
        return ""
    parts = []
    for tok in str(s).split():
        if tok.startswith("[S") and tok.endswith("]"):
            mid = tok[2:-1]
            if mid.isdigit():
                continue
        parts.append(tok)
    return " ".join(parts).strip()


def _split_sentences(text: str) -> list:
    if not text:
        return []
    seps = "。.!?！？"
    buf, out = "", []
    for ch in text:
        buf += ch
        if ch in seps:
            out.append(buf.strip())
            buf = ""
    if buf.strip():
        out.append(buf.strip())
    return out


def market_overview_from_json(json_path: str) -> list:
    """Generate a market overview section from the configured five-forces JSON."""
    p = Path(json_path)
    if not p.exists():
        return ["## 市场概览", "（未找到 five forces 概览文件，跳过。）"]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return ["## 市场概览", "（five forces 概览文件解析失败，跳过。）"]

    lines = ["## 市场概览"]
    outlook = str(data.get("market_outlook") or data.get("outlook") or "").strip()
    reasons = data.get("reasons") or []
    summary = data.get("summary") or data.get("overview") or ""

    if outlook:
        low = outlook.lower()
        zh = outlook
        if low in {"expand", "expansion", "grow", "growing"}:
            zh = "扩张"
        elif low in {"shrink", "contraction", "decline", "declining"}:
            zh = "收缩"
        lines.append(f"**结论：** 市场预计{zh}。")
        if isinstance(reasons, list) and reasons:
            lines.append("**原因概述：**")
            for r in reasons[:4]:
                lines.append(f"- {_strip_cites(str(r))}")
        elif summary:
            for s in _split_sentences(_strip_cites(str(summary)))[:2]:
                lines.append(f"- {s}")
        return lines

    ff_scores = None
    ff = data.get("five_forces")
    if isinstance(ff, dict):
        ff_scores = ff
    elif isinstance(ff, list):
        try:
            tmp = {}
            for x in ff:
                k = x.get("force") or x.get("name")
                v = x.get("score")
                if k is not None and v is not None:
                    tmp[str(k)] = float(v)
            ff_scores = tmp
        except Exception:
            ff_scores = None

    if ff_scores:
        vals = []
        for v in ff_scores.values():
            try:
                vals.append(float(v))
            except Exception:
                pass
        if vals:
            avg = sum(vals) / len(vals)
            if avg < 2.4:
                lines.append("**结论：** 市场预计扩张（综合竞争压力较低）。")
            elif avg > 3.2:
                lines.append("**结论：** 市场预计收缩（综合竞争压力较高）。")
            else:
                lines.append("**结论：** 市场预计平稳（竞争压力中性）。")
            try:
                sorted_items = sorted(((k, float(v)) for k, v in ff_scores.items()), key=lambda x: x[1])
                weakest = ", ".join(k for k, _ in sorted_items[:2])
                strongest = ", ".join(k for k, _ in sorted_items[-2:])
                lines.append("**原因概述：**")
                lines.append(f"- 优势：{weakest}（压力较低，有利于扩张）")
                lines.append(f"- 劣势：{strongest}（压力较高，可能抑制增长）")
            except Exception:
                pass
            return lines

    if summary:
        ss = _split_sentences(_strip_cites(summary))
        if ss:
            lines.append(f"**结论：** {ss[0]}")
    else:
        lines.append("（缺少可用字段以生成概览）")
    return lines


def compose_report_md(
    industry: str,
    ff: Dict[str, Any], ff_evi: List[Evidence],
    md: Dict[str, Any], md_evi: List[Evidence],
    results_photo: str,
    forces_photo: str,
    forces_file: str | Path | None = None,
) -> str:
    import re as _re

    def _strip_line_cites(line: str) -> str:
        # 仅删除 [S12] 这类标记，不改变其它空白与标点，避免破坏 Markdown 结构
        return _re.sub(r"\s*\[S\d+\]\s*", " ", line or "").strip()

    # --- 标题 & 预测图 ---
    blocks = [
        f"# {industry} 市场预测报告",
        f"![市场预测图]({results_photo})",
    ]

    # --- 市场概览（预测图与五力之间） ---
    overview_lines = market_overview_from_json(str(forces_file or DOMAIN.forces_file))
    blocks.extend(overview_lines)

    # --- 五力雷达图 ---
    blocks.append(f"![五力雷达图]({forces_photo})")

    # --- 波特五力分析 ---
    ff_blocks = ["## 波特五力分析"]
    for item in ff.get("five_forces", []) or []:
        ff_blocks.append(f"### {item.get('force','')}")
        ff_blocks.append(f"- 概述：{_strip_line_cites(item.get('summary',''))}")
        for ev in item.get("evidence", []) or []:
            ff_blocks.append(f"- {_strip_line_cites(ev)}")
    blocks.extend(ff_blocks)

    # --- 市场深度分析 ---
    md_blocks = ["## 市场深度分析", "### 关键指标"]
    for m in md.get("key_metrics", []) or []:
        name = m.get("name", "")
        value = _strip_line_cites(m.get("value", ""))
        tm = m.get("time", "")
        md_blocks.append(f"- {name}: {value}（{tm}）")
    if md.get("drivers"):
        md_blocks.append("### 增长驱动")
        for d in md.get("drivers", []) or []:
            md_blocks.append(f"- {_strip_line_cites(d)}")
    if md.get("segments"):
        md_blocks.append("### 区域/细分结构")
        for s in md.get("segments", []) or []:
            md_blocks.append(f"- {_strip_line_cites(s)}")
    md_blocks.append("### 风险与不确定性")
    for r in md.get("risks", []) or []:
        md_blocks.append(f"- {_strip_line_cites(r)}")
    md_blocks.append("### 结论")
    md_blocks.append(_strip_line_cites(md.get("conclusion", "")))
    blocks.extend(md_blocks)

    # 用双换行把各块拼接，保证 Markdown 段落和图片正确渲染
    text = "\n\n".join(blocks)

    # 最后兜底去除思考泄露词，不改变换行
    text = THINK_LEAKAGE_PAT.sub("", text)
    return text



def compose_report_json(
    industry: str,
    ff: Dict[str, Any], ff_evi: List[Evidence],
    md: Dict[str, Any], md_evi: List[Evidence],
) -> str:
    all_evi = {e.sid: {
        "sid": e.sid, "source": e.source, "date": e.date, "url": e.url, "score": e.score
    } for e in (ff_evi + md_evi)}
    payload = {
        "industry": industry,
        "five_forces": ff.get("five_forces", []),
        "market_deep": {
            "key_metrics": md.get("key_metrics", []),
            "drivers": md.get("drivers", []),
            "risks": md.get("risks", []),
            "conclusion": md.get("conclusion", ""),
        },
        "references": [all_evi[k] for k in sorted(all_evi.keys(), key=lambda s: int(s[1:]))],
    }
    # 不在 JSON 中做思考泄露清洗（结构化数据）
    return json.dumps(payload, ensure_ascii=False, indent=2)


def markdown_to_pdf(md_path: str, pdf_path: str):
    """增强版PDF导出，优化中文支持，特别针对标题乱码问题"""
    from pathlib import Path
    md_path = Path(md_path)
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    # 优先使用wkhtmltopdf (通过pdfkit)
    try:
        import pdfkit
        import markdown2
        html = markdown2.markdown(md_path.read_text(encoding="utf-8"))

        # 添加完整的HTML结构和强化的中文字体支持
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <style>
                @font-face {{
                    font-family: 'NotoSansSC';
                    src: url('https://fonts.googleapis.com/css2?family=Noto+Sans+SC&display=swap');
                }}
                body {{
                    font-family: 'NotoSansSC', 'Microsoft YaHei', 'SimSun', Arial, sans-serif;
                }}
                h1, h2, h3, h4, h5, h6 {{
                    font-family: 'NotoSansSC', 'Microsoft YaHei', 'SimSun', Arial, sans-serif;
                    font-weight: bold;
                }}
            </style>
        </head>
        <body>
            {html}
        </body>
        </html>
        """

        options = {
            "encoding": "UTF-8",
            "enable-local-file-access": None,
            "print-media-type": None,
            "page-size": "A4",
            "margin-top": "10mm",
            "margin-bottom": "12mm",
            "margin-left": "12mm",
            "margin-right": "12mm",
        }

        pdfkit.from_string(html, str(pdf_path), options=options)
        print(f"成功使用pdfkit导出PDF: {pdf_path}")
        return
    except Exception as e:
        print(f"pdfkit失败: {e}，尝试其他方法...")

    # 尝试使用pandoc
    import shutil
    import subprocess
    if shutil.which("pandoc"):
        try:
            # 为pandoc创建临时样式文件，强化中文支持
            style_yaml = """
            ---
            CJKmainfont: "SimSun"
            mainfont: "SimSun"
            sansfont: "Microsoft YaHei"
            monofont: "SimSun"
            documentclass: article
            geometry: margin=1in
            ---
            """
            temp_md = md_path.with_suffix('.temp.md')
            with open(temp_md, 'w', encoding='utf-8') as f:
                f.write(style_yaml + "\n\n" + md_path.read_text(encoding='utf-8'))

            subprocess.run(
                ["pandoc", str(temp_md), "-o", str(pdf_path),
                 "--pdf-engine=xelatex",
                 "-V", "CJKmainfont=SimSun"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            temp_md.unlink(missing_ok=True)
            print(f"成功使用pandoc导出PDF: {pdf_path}")
            return
        except subprocess.CalledProcessError as e:
            print(f"pandoc失败: {e}，尝试reportlab...")
            if temp_md.exists():
                temp_md.unlink()

    # reportlab作为最后的方案，增强中文支持
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        from reportlab.lib.utils import ImageReader
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from PIL import Image
        import os
        import re

        # 优先级重排后的中文字体路径
        font_paths = [
            # Linux常见中文字体
            "/usr/share/fonts/truetype/arphic/uming.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            # Windows常见中文字体
            "C:\\Windows\\Fonts\\msyh.ttc",  # 微软雅黑
            "C:\\Windows\\Fonts\\simsun.ttc",  # 宋体
            "C:\\Windows\\Fonts\\simhei.ttf",  # 黑体
            # macOS常见中文字体
            "/System/Library/Fonts/PingFang.ttc",
            "/Library/Fonts/Microsoft/SimHei.ttf",
            "/Library/Fonts/Microsoft/SimSun.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
        ]

        # 寻找可用的中文字体
        cjk_font = None
        for font_path in font_paths:
            if os.path.exists(font_path):
                try:
                    # 注册找到的第一个可用中文字体
                    pdfmetrics.registerFont(TTFont("CJKFont", font_path))
                    cjk_font = "CJKFont"
                    print(f"找到并注册中文字体: {font_path}")
                    break
                except Exception as e:
                    print(f"尝试注册字体{font_path}失败: {e}")

        if not cjk_font:
            print("警告: 未找到合适的中文字体，PDF中文可能显示不正确")

        text = md_path.read_text(encoding="utf-8")
        lines = text.splitlines()

        c = canvas.Canvas(str(pdf_path), pagesize=A4)
        width, height = A4
        left, top = 50, height - 50
        x, y = left, top

        # 基本字体设置
        normal_font_size = 10
        h1_size, h2_size, h3_size = 18, 16, 14
        line_height = 14

        # 辅助函数：选择合适的字体（中文/英文）
        def choose_font(text):
            return "CJKFont" if cjk_font and any(ord(c) > 127 for c in text) else "Helvetica"

        def draw_text_with_font(x, y, text, font_size=10, bold=False):
            font = choose_font(text)
            font_name = font + "-Bold" if bold and font == "Helvetica" else font
            c.setFont(font_name, font_size)
            c.drawString(x, y, text)
            return y - (font_size * 1.2)  # 返回下一行的y位置

        # 文本块渲染函数
        def flush_text_block(buf):
            nonlocal x, y
            if not buf:
                return
            for para in "\n".join(buf).split("\n"):
                words = para.split(" ")
                line = ""
                for w in words:
                    attempt = (line + " " + w).strip()
                    font = choose_font(attempt)
                    if c.stringWidth(attempt, font, normal_font_size) > (width - left - 40):
                        y = draw_text_with_font(x, y, line, normal_font_size)
                        line = w
                    else:
                        line = attempt
                if line:
                    y = draw_text_with_font(x, y, line, normal_font_size)
            buf.clear()
            return y

        buf = []
        image_pat = re.compile(r"!\[(.*?)\]\((.*?)\)")

        for raw in lines:
            # 页面检查：如果空间不足，新建页面
            if y < 60:
                flush_text_block(buf)
                c.showPage()
                x, y = left, top

            # 图片处理
            m = image_pat.search(raw)
            if m:
                flush_text_block(buf)
                alt, img_rel = m.group(1), m.group(2)
                img_path = (md_path.parent / img_rel).resolve()
                try:
                    with Image.open(img_path) as im:
                        max_w = width - left - 40
                        ratio = min(1.0, max_w / im.width)
                        draw_w = im.width * ratio
                        draw_h = im.height * ratio
                        if y - draw_h < 60:
                            c.showPage()
                            x, y = left, top
                        c.drawImage(ImageReader(img_path), x, y - draw_h, width=draw_w, height=draw_h)
                        y = y - draw_h - 10
                except Exception as e:
                    print(f"图片处理错误: {e}")
                    y = draw_text_with_font(x, y, f"[图片无法显示] {alt}", normal_font_size, True)
                continue

            # 标题处理 - 特别优化，确保使用中文字体
            if raw.startswith('#'):
                flush_text_block(buf)
                level = len(raw) - len(raw.lstrip('#'))
                title_text = raw.lstrip('#').strip()

                # 根据标题级别设置字体大小
                if level == 1:
                    y = draw_text_with_font(x, y, title_text, h1_size, True)
                elif level == 2:
                    y = draw_text_with_font(x, y, title_text, h2_size, True)
                else:
                    y = draw_text_with_font(x, y, title_text, h3_size, True)

                y -= 5  # 标题后额外间距
                continue

            # 普通文本处理
            if not raw.strip():
                flush_text_block(buf)
                y -= line_height // 2
            else:
                buf.append(raw)

        # 处理剩余文本
        flush_text_block(buf)
        c.save()
        print(f"成功使用reportlab导出PDF: {pdf_path}")

    except Exception as e:
        print(f"PDF导出完全失败: {e}")
        raise RuntimeError(f"无法导出PDF: {e}")

# ===================== CLI =====================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="基于 Qdrant 的证据化行业报告生成 CLI（五力在前，深度在后）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # 主题与范围
    p.add_argument("--industry", type=str, default=DOMAIN.industry, help="行业名称（写入报告标题与 prompt）")
    p.add_argument("--topic", type=str, default=DOMAIN.topic, help="检索主题/话题 context")

    # Qdrant
    p.add_argument("--qdrant-url", type=str, default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"), help="Qdrant 服务器 URL")
    p.add_argument("--qdrant-api-key", type=str, default=os.getenv("QDRANT_API_KEY", None), help="Qdrant API Key（如启用鉴权）")
    p.add_argument("--collection-name", type=str, default="qdrant", help="Qdrant 集合名")
    p.add_argument("--vector-name", type=str, default="", help="集合中用于检索的向量名称")
    p.add_argument("--top-k", type=int, default=8, help="每轮检索的文档上限")
    p.add_argument("--use-mmr", default=True, help="是否启用简单 MMR 去冗")

    # 模型
    p.add_argument("--model-name", type=str, default=os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"), help="HF 模型名或本地路径")
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu", "mps", None], help="推理设备；默认自动")
    p.add_argument("--cache-dir", type=str, default="../cache", help="HF 模型缓存目录")
    p.add_argument("--max-new-tokens", type=int, default=2048, help="单次生成最大新 token 数")
    p.add_argument("--temperature", type=float, default=0.3, help="采样温度")
    p.add_argument("--embed-model", type=str, default="BAAI/bge-base-zh-v1.5", help="用于 Qdrant 检索的句向量模型")

    # 额外关键词
    p.add_argument("--extra", type=str, nargs="*", default=DOMAIN.queries, help="额外检索关键词，优先加入查询扩展")

    # 输出
    p.add_argument("--output", type=str, default="market_report.md", help="输出文件路径")
    p.add_argument("--format", type=str, default="md", choices=["md", "json"], help="输出格式")

    # 其他
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--result-photo", type=str, default="save/next_step_prediction.png", help="预测结果条形图路径")
    p.add_argument("--forces-photo", dest="forces_photo", type=str, default="save/industry_forces_radar.png", help="五力分析雷达图路径")
    p.add_argument("--forces-file", type=str, default=DOMAIN.forces_file, help="五力分析 JSON 路径")
    p.add_argument("--support-dir", type=str, default=DOMAIN.support_dir, help="行业资料目录")
    p.add_argument("--export-pdf", type=str, default="../report_out/market_report.pdf", help="将最终 Markdown 同步导出为 PDF 的路径；留空则不导出")

    return p.parse_args()


def main():
    args = parse_args()

    # 随机种子（影响采样）
    try:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        if torch.cuda.is_available():
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
    except Exception:
        pass

    # Qdrant
    try:
        client = QdrantClient(url=args.qdrant_url, api_key=args.qdrant_api_key, prefer_grpc=False)
        # 简单健康检查（可选）
        _ = client.get_collections()
    except Exception as e:
        raise SystemExit(f"[ERR] 连接 Qdrant 失败：{e}")

    # 模型（如与你项目**完全重复**，可在此处替换为已有加载逻辑）
    llm = LLM(args.model_name, cache_dir=args.cache_dir, device=args.device)
    embedder = Embedder(model_name=args.embed_model)  # 或 "BAAI/bge-small-zh-v1.5"
    # 第一步：五力分析
    ff_json, ff_evi, _ = step_five_forces(
        industry=args.industry,
        topic=args.topic,
        client=client,
        llm=llm,
        collection_name=args.collection_name,
        top_k=args.top_k,
        vector_name=args.vector_name,
        use_mmr=args.use_mmr,
        extra_keywords=args.extra,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        embedder=embedder,
        support_dir=args.support_dir,
    )

    # 第二步：市场深度分析
    md_json, md_evi, _ = step_market_deep(
        industry=args.industry,
        topic=args.topic,
        client=client,
        llm=llm,
        collection_name=args.collection_name,
        top_k=args.top_k,
        vector_name=args.vector_name,
        use_mmr=args.use_mmr,
        extra_keywords=args.extra,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        embedder=embedder,
        support_dir=args.support_dir,
    )

    # 组装并保存
    ensure_dir(args.output)
    if args.format == "md":
        out_text = compose_report_md(
            args.industry,
            ff_json,
            ff_evi,
            md_json,
            md_evi,
            args.result_photo,
            args.forces_photo,
            args.forces_file,
        )
    else:
        out_text = compose_report_json(args.industry, ff_json, ff_evi, md_json, md_evi)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(out_text)

    print(f"[OK] 报告已生成 → {os.path.abspath(args.output)}")

    report_path = Path(args.output)
    # ===== 新增：导出 PDF =====
    pdf_path = args.export_pdf
    try:
        markdown_to_pdf(report_path, pdf_path)
        logger.info("✅ PDF 已导出 → %s", pdf_path)
    except Exception as e:
        logger.warning("⚠️ PDF 导出失败：%s", e)

    return report_path
if __name__ == "__main__":
    main()
