import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import sys
import re
import json
import yaml
import argparse
import traceback
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Any

import qdrant_client
from qdrant_client.http import models as rest
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from domain_config import get_domain_config, resolve_project_path

DOMAIN = get_domain_config()

# 导入 prompt_manager
from prompt_manager import get_prompt as get_pm_prompt

# 可选本地 LLM
try:
    import requests
    HAS_REQUESTS = True
except Exception:
    HAS_REQUESTS = False

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    HAS_TRANSFORMERS = True
except Exception:
    HAS_TRANSFORMERS = False


# 读取配置
CONFIG_FILE = "config.yml"
with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

config.setdefault("rag", {})
config["rag"].setdefault("queries", DOMAIN.queries)

EMBED_MODEL = config.get("embedding_model", "sentence-transformers/all-mpnet-base-v2")
QDRANT_URL = config.get("qdrant_url", "http://localhost:6333")
COLLECTION = config.get("collection_name", "qdrant")

TEXT_FIELD_CFG = config.get("text_field")        # 优先文本字段（可留空自动探测）
SOURCE_FIELD_CFG = config.get("source_field")    # 优先来源字段
VECTOR_NAME_CFG = config.get("vector_name")      # 命名向量可选

# LLM 配置
LLM_CONF = config.get("llm", {}) or {}
LLM_TYPE = LLM_CONF.get("model_type", "ollama")  # none | ollama | transformers
LLM_NAME = LLM_CONF.get("model_name", "deepseek-r1")
OLLAMA_URL_RAW = LLM_CONF.get("ollama_url", "http://localhost:11434")  # 可传根地址或 /api/generate
MAX_CONTEXT_CHARS = int(config.get("max_context_chars", 8000))
DIGEST_SENTENCES_PER_CHUNK = int(config.get("digest_sentences_per_chunk", 5))
TOP_K_PER_KEYWORD_DEFAULT = int(config.get("rag", {}).get("similarity_top_k", 3))

# 五力角色定义（已移除硬编码的 prompt）
PORTER_ROLES: Dict[str, Dict[str, str]] = {
    "competitor": {
        "name": "现有竞争者的竞争",
        "file_name": "competitive_rivalry.txt",
    },
    "supplier": {
        "name": "供应商议价能力",
        "file_name": "supplier_power.txt",
    },
    "purchaser": {
        "name": "购买者议价能力",
        "file_name": "buyer_power.txt",
    },
    "potential_entrant": {
        "name": "潜在进入者威胁",
        "file_name": "new_entrant_threat.txt",
    },
    "substitute": {
        "name": "替代品威胁",
        "file_name": "substitute_threat.txt",
    },
}

class Response(BaseModel):
    search_result: str
    source: str
    formatted_sources: str


def strip_reasoning(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"```(?:thinking|reasoning|thought|chain_of_thought)[\s\S]*?```", "", text, flags=re.IGNORECASE)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def sanitize_text(t: str) -> str:
    """剔除 JSON/路径/免责声明/页码等噪声，只保留可读语句"""
    if not isinstance(t, str):
        return ""
    s = t

    # 去除明显的 Node/metadata JSON 段
    s = re.sub(r'\"id_\"\s*:\s*\"[^\"]+\"', '', s)
    s = re.sub(r'\"embedding\"\s*:\s*null', '', s, flags=re.IGNORECASE)
    s = re.sub(r'\"metadata\"\s*:\s*\{[\s\S]*?\}', '', s)
    s = re.sub(r'\"relationships\"\s*:\s*\{[\s\S]*?\}', '', s)
    s = re.sub(r'\{[\s\S]*?\}\s*', ' ', s)  # 粗暴兜底去除大括号块（避免把正文清空，后面还会修剪）

    # 去除路径/文件名/哈希
    s = re.sub(r'([A-Za-z]:\\|/)[^\s]{3,}', ' ', s)
    s = re.sub(r'[a-f0-9]{32,}', ' ', s)

    # 去除典型免责声明/做市商提示/仅供参考
    s = re.sub(r'仅供参考|不得作为|投资建议|免责声明|做市商|流通量提供者', ' ', s)

    # 去除孤立页码行和单字/极短行
    lines = [ln.strip() for ln in re.split(r'[\r\n]+', s)]
    cleaned = []
    for ln in lines:
        if re.fullmatch(r'\d{1,3}', ln):
            continue
        if len(ln) < 4:
            continue
        cleaned.append(ln)
    s = " ".join(cleaned)

    # 只保留中英文、数字、常见标点
    s = re.sub(r'[^0-9A-Za-z\u4e00-\u9fa5，。；、：：！？!?\-（）()%/ \.\n]', ' ', s)
    s = re.sub(r'\s{2,}', ' ', s).strip()

    # 若清洗后过短，返回空表示这段不适合作为证据
    return s if len(s) >= 20 else ""


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[。；！？!?\n])", text)
    return [p.strip() for p in parts if p.strip()]


def score_sentence(s: str) -> int:
    focus = list(dict.fromkeys([
        DOMAIN.industry,
        *DOMAIN.queries,
        "价格",
        "份额",
        "增长",
        "集中度",
        "替代",
        "进入",
        "供应",
        "需求",
        "成本",
        "壁垒",
        "认证",
    ]))
    score = 0
    score += min(len(s) // 20, 5)
    score += sum(1 for w in focus if w in s)
    if re.search(r"\d+(\.\d+)?%|\d{4}年|[0-9]{2,}", s):
        score += 2
    return score


def digest_evidence(texts: List[str], max_chars: int, per_chunk: int) -> str:
    digests: List[str] = []
    total = 0
    for t in texts:
        sents = split_sentences(t)
        scored = sorted(sents, key=lambda x: (-score_sentence(x), -len(x)))
        pick = []
        for s in scored:
            pick.append(s)
            if len(pick) >= per_chunk:
                break
        piece = " ".join(pick)
        if not piece:
            continue
        if total + len(piece) > max_chars:
            remain = max_chars - total
            if remain <= 0:
                break
            piece = piece[:remain]
        digests.append(piece)
        total += len(piece)
        if total >= max_chars:
            break
    if not digests and texts:
        digests = [texts[0][:max_chars]]
    return "\n".join(digests)


class LocalLLM:
    def __init__(self):
        self.type = LLM_TYPE
        self.name = LLM_NAME
        self.ollama_url = OLLAMA_URL_RAW
        self.ok = False
        if self.type == "ollama":
            if not HAS_REQUESTS:
                print("提示: 未安装 requests，Ollama 将不可用。")
            else:
                self.ok = True
                # 端点规范化，自动指向 /api/generate
                self.endpoint = self._normalize_ollama_endpoint(self.ollama_url)
                print(f"本地LLM: 使用 Ollama -> {self.name} ({self.endpoint})")
        elif self.type == "transformers":
            if not HAS_TRANSFORMERS:
                print("提示: 未安装 transformers/torch，Transformers 将不可用。")
            else:
                try:
                    print(f"正在加载本地 Transformers 模型: {self.name}")
                    self.tokenizer = AutoTokenizer.from_pretrained(self.name, trust_remote_code=True)
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.name, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
                    )
                    self.ok = True
                    print("本地 Transformers 模型加载成功")
                except Exception as e:
                    print(f"Transformers 加载失败: {e}")
                    self.ok = False
        else:
            print("未启用本地LLM（llm.model_type=none）。")

    @staticmethod
    def _normalize_ollama_endpoint(url: str) -> str:
        u = url.strip().rstrip("/")
        # 兼容传根地址或已含 api/generate 的地址
        if u.endswith("/api/generate"):
            return u
        if u.endswith("/api"):
            return u + "/generate"
        if u.endswith(":11434") or u.startswith("http://") or u.startswith("https://"):
            return u + "/api/generate"
        # 兜底
        return "http://localhost:11434/api/generate"

    def generate(self, prompt: str, system_prompt: str = "", max_tokens: int = 900) -> str:
        if not self.ok:
            return ""
        if self.type == "ollama":
            try:
                data = {
                    "model": self.name,
                    "prompt": prompt,
                    "system": system_prompt,
                    "stream": False,
                    "keep_alive": "5m",
                    "options": {
                        "temperature": 0.35,
                        "top_p": 0.9,
                        "num_ctx": 8192,
                        "num_predict": max_tokens
                    }
                }
                resp = requests.post(self.endpoint, json=data, timeout=300)
                if resp.status_code == 200:
                    out = resp.json().get("response", "").strip()
                    return strip_reasoning(out)
                print(f"[Ollama错误 {resp.status_code}] {resp.text[:200]}")
                return ""
            except Exception as e:
                print(f"[Ollama调用失败] {e}")
                return ""
        if self.type == "transformers":
            try:
                full = f"System: {system_prompt}\n\nUser: {prompt}\n\nAssistant:" if system_prompt else f"User: {prompt}\n\nAssistant:"
                inputs = self.tokenizer(full, return_tensors="pt").to(self.model.device)
                with torch.no_grad():
                    out = self.model.generate(
                        **inputs, max_new_tokens=max_tokens, do_sample=True, temperature=0.35, top_p=0.9
                    )
                text = self.tokenizer.decode(out[0], skip_special_tokens=True)
                return strip_reasoning(text[len(full):].strip())
            except Exception as e:
                print(f"[Transformers生成失败] {e}")
                return ""
        return ""


class QdrantInspector:
    def __init__(self, client: qdrant_client.QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    def info(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {}
        try:
            col = self.client.get_collection(self.collection)
            vecs = getattr(col, "config", col).params.vectors
            if hasattr(vecs, "size"):
                data["vector_config"] = {"type": "single", "size": vecs.size, "distance": vecs.distance}
                data["vector_names"] = []
            elif isinstance(vecs, dict):
                names = list(vecs.keys())
                data["vector_config"] = {"type": "named", "names": names}
                data["vector_names"] = names
            cnt = self.client.count(self.collection, exact=False)
            data["points_count"] = getattr(cnt, "count", 0)
            pts, _ = self.client.scroll(self.collection, limit=5, with_payload=True)
            keys = set()
            samples = []
            for p in pts or []:
                payload = getattr(p, "payload", {}) or {}
                keys.update(payload.keys())
                str_fields = {k: v for k, v in payload.items() if isinstance(v, str) and len(v.strip()) > 0}
                top_strings = sorted(str_fields.items(), key=lambda kv: len(kv[1]), reverse=True)[:2]
                samples.append({"id": getattr(p, "id", None), "top_strings": top_strings})
            data["payload_keys"] = list(keys)
            data["payload_samples"] = samples
        except Exception as e:
            data["error"] = f"集合自检失败: {e}"
        return data


class RobustRAG:
    def __init__(self, vector_name: Optional[str] = None, debug: bool = True):
        if not QDRANT_URL or not COLLECTION:
            raise RuntimeError("请在 config.yml 中配置 qdrant_url 和 collection_name")
        self.embed = SentenceTransformer(EMBED_MODEL)
        self.client = qdrant_client.QdrantClient(url=QDRANT_URL)
        self.collection = COLLECTION
        self.vector_name = vector_name or VECTOR_NAME_CFG
        self.debug = debug

        insp = QdrantInspector(self.client, self.collection)
        info = insp.info()
        print(f"[集合自检] 点数: {info.get('points_count')} | 向量配置: {info.get('vector_config')}")
        vn = info.get("vector_names") or []
        if vn and not self.vector_name:
            self.vector_name = vn[0]
            print(f"[集合自检] 命名向量: {vn} | 将使用: {self.vector_name}")
        if info.get("payload_keys"):
            print(f"[集合自检] 常见payload键: {info['payload_keys'][:10]}")
        if info.get("payload_samples"):
            print(f"[集合自检] 示例字符串字段（前5点）：")
            for i, s in enumerate(info["payload_samples"], 1):
                print(f"  - 点{i} 可能的文本字段: {[k for k, _ in s['top_strings']]}")

        self.text_fields_try = ([TEXT_FIELD_CFG] if TEXT_FIELD_CFG else []) + \
                               ["_node_content", "text", "content", "page_content", "text_content", "chunk", "document", "body"]
        self.source_fields_try = ([SOURCE_FIELD_CFG] if SOURCE_FIELD_CFG else []) + \
                                 ["file_path", "source", "file", "path", "url", "doc_id", "file_name"]

    def _extract_text_source(self, payload: dict) -> Tuple[Optional[str], Optional[str]]:
        if not isinstance(payload, dict):
            return None, None
        # 文本字段优先
        text = None
        for k in self.text_fields_try:
            if k in payload and isinstance(payload[k], str) and payload[k].strip():
                text = payload[k].strip()
                break
        # 自动挑选最长字符串（如果没找到）
        if not text:
            str_items = [(k, v) for k, v in payload.items() if isinstance(v, str) and len(v.strip()) >= 50]
            if str_items:
                k, v = max(str_items, key=lambda kv: len(kv[1]))
                text = v.strip()
                if self.debug:
                    print(f"[自动探测文本字段] 选取 {k} 作为文本字段（长度 {len(text)}）")
        # 来源字段
        src = None
        for k in self.source_fields_try:
            if k in payload and isinstance(payload[k], str) and payload[k].strip():
                src = payload[k].strip()
                break
        # 清洗文本
        if text:
            text = sanitize_text(text)
        return (text if text else None), (src if src else None)

    def _query_points(self, query_text: str, vec, limit: int):
        try:
            query_list = [
                rest.Query(
                    query=rest.FusionQuery(fusion=rest.Fusion.RRF),
                    prefetch=[
                        rest.Prefetch(
                            query=vec,
                            using=self.vector_name,
                            limit=limit
                        ),
                        rest.Prefetch(
                            query=rest.SparseVector(
                                name=self.vector_name,
                                vector=rest.TextSparseVector(text=query_text)
                            ),
                            limit=limit
                        )
                    ]
                )
            ]
            res = self.client.query_points(
                collection_name=self.collection,
                query=query_list,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            ).points
            return res or []
        except Exception as e:
            print(f"[Qdrant] query_points 异常，回退至纯向量搜索: {e}")
            try:
                # Fallback to pure vector search
                if self.vector_name:
                    res = self.client.query_points(
                        collection_name=self.collection,
                        query=vec,
                        limit=limit,
                        with_payload=True,
                        with_vectors=False,
                        using=self.vector_name
                    ).points
                else:
                    res = self.client.query_points(
                        collection_name=self.collection,
                        query=vec,
                        limit=limit,
                        with_payload=True,
                        with_vectors=False,
                    ).points
                return res or []
            except Exception as e_fallback:
                print(f"[Qdrant] 纯向量搜索回退失败: {e_fallback}")
                return []

    def _search_once(self, query_text: str, top_k: int) -> List[Dict]:
        try:
            vec = self.embed.encode(query_text).tolist()
            results = self._query_points(query_text, vec, top_k)
        except Exception as e:
            print(f"向量编码/检索异常: {e}")
            return []

        items = []
        for r in results:
            payload = getattr(r, "payload", None)
            if not payload:
                continue
            text, src = self._extract_text_source(payload)
            if not text:
                # 清洗后为空则跳过该点，避免把 JSON/噪声做“证据”
                continue
            items.append({
                "text": text,
                "source": src or os.path.basename(payload.get("file_path", "")) or "未知来源",
                "score": getattr(r, "score", 0.0)
            })
        return items

    def search_with_keywords(self, keywords: List[str], top_k_per_keyword: int = TOP_K_PER_KEYWORD_DEFAULT) -> List[Dict]:
        if isinstance(keywords, str):
            keywords = [keywords]
        merged: List[Dict] = []
        for kw in keywords:
            q = f"{DOMAIN.industry} {kw}" if DOMAIN.industry not in kw else kw
            part = self._search_once(q, top_k_per_keyword)
            print(f"关键词 [{kw}] 命中 {len(part)} 条")
            merged.extend(part)
        if not merged:
            fallback_query = f"{DOMAIN.industry} 行业 市场"
            print(f"未命中，使用备用查询: '{fallback_query}'")
            merged = self._search_once(fallback_query, max(3, top_k_per_keyword))
        if not merged:
            try:
                print("仍未命中，尝试 scroll 兜底抓取内容")
                pts, _ = self.client.scroll(self.collection, limit=50, with_payload=True)
                for p in pts or []:
                    payload = getattr(p, "payload", {}) or {}
                    text, src = self._extract_text_source(payload)
                    if text:
                        merged.append({"text": text, "source": src or "未知来源", "score": 0.0})
            except Exception as e:
                print(f"scroll 兜底失败: {e}")
        # 去重
        seen = set()
        uniq = []
        for it in merged:
            key = it["text"][:200]
            if key not in seen:
                seen.add(key)
                uniq.append(it)
        return uniq


def build_system_prompt() -> str:
    return (
        "你是一位资深的商业分析师。仅输出最终结论，不要展示推理过程或思维链。"
        "请基于提供的证据Digest进行分析，避免大段引用原文，用你自己的话复述。"
        "输出必须按“现状-驱动因素-趋势-影响-建议”分节，结论要可执行。"
    )


def build_user_prompt(role_prompt_key: str, texts: List[str], keywords: List[str]) -> str:
    # 从 prompt_manager 获取 prompt
    role_prompt = get_pm_prompt("porter_five_forces_agent", role_prompt_key)
    if not role_prompt:
        raise ValueError(f"在 prompt.yaml 中未找到 porter_five_forces_agent.{role_prompt_key} 的 prompt")
    role_prompt = role_prompt.format(industry=DOMAIN.industry)

    digest = digest_evidence(texts, max_chars=MAX_CONTEXT_CHARS, per_chunk=DIGEST_SENTENCES_PER_CHUNK)
    return (
        f"检索关键词：{', '.join(keywords)}。\n"
        "下方为证据Digest（已提取关键句，避免冗长原文）：\n"
        f"{digest}\n\n"
        "分析任务：\n"
        f"{role_prompt}\n"
        "请按五个分节输出，使用清晰的小标题与要点列表。不要贴出原文，不要包含思维链。"
    )


def naive_extractive_summary(texts: List[str]) -> str:
    dig = digest_evidence(texts, max_chars=min(MAX_CONTEXT_CHARS, 6000), per_chunk=4)
    sents = split_sentences(dig)
    def seg(a, b): return "\n- " + "\n- ".join(sents[a:b]) if sents[a:b] else "\n- （证据不足，建议补充数据）"
    return (
        "基于检索材料的抽取式分析草稿（建议使用本地LLM以获得更高质量分析）：\n"
        f"1. 现状:{seg(0, 6)}\n\n"
        f"2. 驱动因素:{seg(6, 10)}\n\n"
        f"3. 趋势:{seg(10, 14)}\n\n"
        f"4. 影响:{seg(14, 18)}\n\n"
        f"5. 建议:{seg(18, 22)}"
    )


class Analyzer:
    def __init__(self, vector_name: Optional[str] = None, debug: bool = True):
        self.rag = RobustRAG(vector_name=vector_name, debug=debug)
        self.llm = LocalLLM()

    def analyze_all(self, keywords: List[str], top_k_per_keyword: int = TOP_K_PER_KEYWORD_DEFAULT) -> Dict[str, Response]:
        hits = self.rag.search_with_keywords(keywords, top_k_per_keyword)
        texts = [h["text"] for h in hits]
        sources = [h["source"] for h in hits]
        formatted_sources = "\n".join(f"来源 {i+1}: {src}" for i, src in enumerate(sources)) if sources else "无可用来源"

        results: Dict[str, Response] = {}
        for key, role in PORTER_ROLES.items():
            print(f"开始分析：{role['name']}")
            if texts:
                sys_prompt = build_system_prompt()
                # 传递 prompt 的 key，而不是完整的 prompt
                user_prompt = build_user_prompt(key, texts, keywords)
                out = self.llm.generate(user_prompt, system_prompt=sys_prompt, max_tokens=1100) if self.llm.ok else ""
                analysis = out if out.strip() else naive_extractive_summary(texts)
            else:
                analysis = "未检索到可用证据内容。请检查数据源或关键词。"
            results[key] = Response(
                search_result=analysis,
                source=sources[0] if sources else "无",
                formatted_sources=formatted_sources,
            )
        return results


def save_outputs(responses: Dict[str, Response], include_sources: bool = False, support_dir: str | Path | None = None):
    output_dir = Path(support_dir or DOMAIN.support_dir)
    if not output_dir.is_absolute():
        output_dir = resolve_project_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for key, role in PORTER_ROLES.items():
        resp = responses.get(key)
        path = output_dir / role["file_name"]
        with open(path, "w", encoding="utf-8") as f:
            if resp:
                # 仅保存模型分析文本；如需来源可传 include_sources=True
                f.write(resp.search_result.strip())
                if include_sources and resp.formatted_sources and resp.formatted_sources != "无可用来源":
                    f.write("\n\n来源:\n")
                    f.write(resp.formatted_sources)
            else:
                f.write("未产生分析内容。")
        print(f"已保存: {path}")


def parse_args():
    p = argparse.ArgumentParser(description="通用行业五力模型分析（Qdrant检索 + 证据清洗 + 本地LLM）")
    p.add_argument("--industry", default=DOMAIN.industry, help="行业名称")
    p.add_argument("--support-dir", default=DOMAIN.support_dir, help="行业资料输出目录")
    p.add_argument("--queries", type=str, default=None, help="查询关键词，逗号分隔或JSON数组")
    p.add_argument("--similarity_top_k", type=int, default=TOP_K_PER_KEYWORD_DEFAULT, help="每关键词top_k")
    p.add_argument("--vector-name", type=str, default=VECTOR_NAME_CFG, help="Qdrant命名向量名称（如配置多向量）")
    p.add_argument("--include-sources", action="store_true", help="输出中追加来源列表")
    return p.parse_args()


def load_keywords(queries_input) -> List[str]:
    if isinstance(queries_input, list):
        return queries_input
    if queries_input is None:
        return config["rag"]["queries"]
    try:
        val = json.loads(queries_input)
        if isinstance(val, list):
            return [str(x) for x in val]
    except json.JSONDecodeError:
        pass
    return [x.strip() for x in str(queries_input).split(",") if x.strip()]


if __name__ == "__main__":
    print("运行：通用行业五力模型分析（Qdrant检索 + 证据清洗 + 本地LLM）")
    try:
        args = parse_args()
        DOMAIN.industry = args.industry
        DOMAIN.support_dir = args.support_dir
        kws = load_keywords(args.queries)
        # 假设 prompt_manager.py 和 app.py 在同一目录，且 _Config 在上一级
        # 如果不是，你可能需要调整 prompt_manager 的初始化路径
        # prompt_manager = PromptManager(config_path="../_Config/prompt.yaml")
        # 但由于我们使用了全局便捷函数，这里不需要手动实例化。
        print(f"使用关键词: {kws}")
        analyzer = Analyzer(vector_name=args.vector_name, debug=True)
        res = analyzer.analyze_all(kws, args.similarity_top_k)
        save_outputs(res, include_sources=args.include_sources, support_dir=args.support_dir)
        print(f"完成，五个维度结果已写入 {args.support_dir}")
    except Exception as e:
        print(f"运行失败: {e}")
        traceback.print_exc()
        sys.exit(1)
