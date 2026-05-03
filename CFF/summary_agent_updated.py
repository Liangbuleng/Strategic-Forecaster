from __future__ import annotations
import os
import sys
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# ---------------------------------------------------------------------------
# Environment tweaks — HuggingFace mirrors & CUDA mem
# ---------------------------------------------------------------------------
os.environ.setdefault("HF_HOME", r".\\cache")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")
os.environ.setdefault("CURL_CA_BUNDLE", "")

import logging
from dataclasses import dataclass
import json, re, textwrap
from pathlib import Path
from typing import Dict, List, Tuple, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from domain_config import get_domain_config, resolve_project_path

DOMAIN = get_domain_config()

# 添加日志配置
logging.basicConfig(format="%(levelname)s | %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional matplotlib — gracefully degrade if missing
# ---------------------------------------------------------------------------
try:
    import matplotlib.pyplot as _plt  # type: ignore
    _HAS_MPL = True
except ModuleNotFoundError:  # sandbox 环境缺包时优雅降级
    _HAS_MPL = False

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# ---------------------------------------------------------------------------
# Configuration & CLI
# ---------------------------------------------------------------------------

@dataclass
class Config:
    industry: str = DOMAIN.industry
    evidence_root: str = DOMAIN.support_dir
    output_file: str = DOMAIN.forces_file
    model: str | None = None
    device: str | None = None  # "cuda:0" / "cpu"
    cache_dir: str | None = None
    max_new_tokens: int = 256
    temperature: float = 0.7
    debug: bool = False
    plot_radar: bool = True
    max_retry: int = 3
    trust_remote_code: bool = True
TEXT_NOT_FOUND_MSG = (
    "[ERROR] No .txt files found under evidence_root; please provide reasoning"
)

SCORE_PROMPT = textwrap.dedent(
    """
    你是一位产业分析专家。阅读下述文本（关于{industry}行业五力分析的论证），\
    根据波特五力模型为每个维度打分（0‑100，0最低强度，100最高），并给出\
    市场展望 expand / shrink / stable，以及一句 20‑40 字中文论据。\
    **仅输出 JSON**，格式如下（数值均为占位XX，请勿照抄）：\
    {{\"threat_of_new_entrants\":XX, \"bargaining_power_of_suppliers\":XX,\
     \"bargaining_power_of_buyers\":XX, \"threat_of_substitutes\":XX,\
     \"competitive_rivalry\":XX, \"market_outlook\": \"expand\",\
     \"rationale\": \"XX\"}}\n\n    文本如下：<<<{context}>>>\n    """
)

FORCE_KEYS = [
    "threat_of_new_entrants",
    "bargaining_power_of_suppliers",
    "bargaining_power_of_buyers",
    "threat_of_substitutes",
    "competitive_rivalry",
]

MARKET_OUTLOOK_SET = {"expand", "shrink", "stable"}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def read_evidence(root: Path, debug=False) -> str:
    txt_files = list(root.rglob("*.txt"))
    if debug:
        print("[DEBUG] evidence files:", [f.name for f in txt_files])
    if not txt_files:
        raise FileNotFoundError(TEXT_NOT_FOUND_MSG)

    chunks: List[str] = []
    for fp in txt_files:
        raw = fp.read_bytes()
        txt: Optional[str] = None
        # multi‑encoding try
        for enc in ("utf-8", "gbk", "big5", "latin-1"):
            try:
                txt = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if txt is None:
            txt = raw.decode("utf-8", errors="ignore")
        chunks.append(txt)
        if debug:
            print(f"[DEBUG] {fp.name}: {len(txt)} chars ->", txt[:80].replace("\n", " "))
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# 模型加载 - 添加三阶段加载逻辑
# ---------------------------------------------------------------------------

def _from_pretrained(name: str, cache: str, device: str, local_only: bool = False, trust_remote_code: bool = True):
    """统一的 from_pretrained 封装"""
    kw = dict(
        cache_dir=cache,
        trust_remote_code=trust_remote_code,
    )
    if local_only:
        kw["local_files_only"] = True

    # 自动设置 torch_dtype
    if device and device.startswith("cuda"):
        kw["torch_dtype"] = torch.float16

    tok = AutoTokenizer.from_pretrained(name, **kw)
    mdl = AutoModelForCausalLM.from_pretrained(name, **kw)
    return tok, mdl


def _load_model(name: str, cache: str, device: str, trust_remote_code: bool) -> Tuple[
    AutoTokenizer, AutoModelForCausalLM]:
    """三阶段加载策略: 本地缓存 → 镜像站 → 官方源"""
    original_endpoint = os.environ.get("HF_ENDPOINT", None)

    # 1) local cache only
    try:
        tok, mdl = _from_pretrained(name, cache, device, local_only=True, trust_remote_code=trust_remote_code)
        logger.info("✅ 本地缓存命中，模型已加载：%s", name)
        return tok, mdl
    except Exception as e_local:
        logger.warning("⚠️ 本地缓存缺失：%s", e_local)

    # 2) try mirror endpoint
    try:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        tok, mdl = _from_pretrained(name, cache, device, local_only=False, trust_remote_code=trust_remote_code)
        logger.info("⬇️ 已通过 hf-mirror.com 成功下载模型：%s", name)
        return tok, mdl
    except Exception as e_mirror:
        logger.warning("⚠️ 镜像下载失败：%s", e_mirror)

    # 3) fallback to official
    try:
        if original_endpoint is not None:
            os.environ["HF_ENDPOINT"] = original_endpoint
        else:
            os.environ.pop("HF_ENDPOINT", None)
        tok, mdl = _from_pretrained(name, cache, device, local_only=False, trust_remote_code=trust_remote_code)
        logger.info("⬇️ 已通过 huggingface.co 下载模型：%s", name)
        return tok, mdl
    finally:
        # 恢复现场，避免影响进程中其它 HF 调用
        if original_endpoint is not None:
            os.environ["HF_ENDPOINT"] = original_endpoint
        else:
            os.environ.pop("HF_ENDPOINT", None)


def build_pipeline(cfg: Config):
    """改进后的构建管道函数，使用三阶段加载策略"""
    if cfg.model is None:
        raise ValueError("model must be specified")

    # 使用三阶段加载策略
    tok, mdl = _load_model(
        name=cfg.model,
        cache=cfg.cache_dir,
        device=cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        trust_remote_code=cfg.trust_remote_code
    )

    # 将模型移到指定设备
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    mdl = mdl.to(device)
    mdl.eval()

    pipe = pipeline(
        "text-generation",
        model=mdl,
        tokenizer=tok,
        device=device,
        max_new_tokens=cfg.max_new_tokens,
        do_sample=True,
    )
    return pipe


def parse_json(text: str, debug: bool = False) -> dict | None:
    # Early exit for tiny strings
    if "{" not in text or "}" not in text:
        if debug:
            print("[WARN] no braces found in text")
        return None

    for start in (m.start() for m in re.finditer(r"{", text)):
        for end in range(text.find("}", start) + 1, len(text) + 1):
            if end == 0:  # no closing brace yet
                break
            candidate = text[start:end]
            try:
                parsed = json.loads(candidate)
                if debug:
                    print("[DEBUG] raw LLM slice:", candidate)
                return parsed
            except json.JSONDecodeError:
                continue  # continue extending end index
            except Exception as e:
                if debug:
                    print("[WARN] unexpected json error", e)
                return None
    if debug:
        print("[WARN] JSON parse failed after exhaustive search")
    return None


# ---------------------------------------------------------------------------
# Validation utils
# ---------------------------------------------------------------------------

def validate_scores(js: Dict | None) -> Tuple[bool, str]:
    """Return (ok, reason) describing why validation failed."""
    if not js:
        return False, "empty or unparsable JSON"

    miss = [k for k in FORCE_KEYS + ["market_outlook", "rationale"] if k not in js]
    if miss:
        return False, f"missing keys: {miss}"

    # numeric fields
    for k in FORCE_KEYS:
        v = js[k]
        try:
            v_num = int(round(float(v)))
        except (TypeError, ValueError):
            return False, f"{k} not numeric: {v}"
        if not (0 <= v_num <= 100):
            return False, f"{k} out of range: {v_num}"
        js[k] = v_num  # normalize

    uniq_vals = {js[k] for k in FORCE_KEYS}
    if len(uniq_vals) == 1 and uniq_vals.pop() in {0, 999}:
        return False, "all numeric fields identical template values"

    out = str(js["market_outlook"]).lower()
    if out not in MARKET_OUTLOOK_SET:
        return False, f"market_outlook invalid: {out}"
    js["market_outlook"] = out

    if not str(js["rationale"]).strip():
        return False, "empty rationale"

    return True, "ok"


# ---------------------------------------------------------------------------
# Radar plot util
# ---------------------------------------------------------------------------

def save_radar(js: dict, path: Path):
    if not _HAS_MPL:
        print("[WARN] matplotlib not installed – skip radar plot")
        return
    import math

    values = [js[k] for k in FORCE_KEYS]
    labels = ["新进入者", "供应商议价", "买方议价", "替代品威胁", "竞争强度"]
    angles = [n / float(len(labels)) * 2 * math.pi for n in range(len(labels))]
    values += values[:1]
    angles += angles[:1]

    _plt.figure(figsize=(6, 6))
    ax = _plt.subplot(111, polar=True)
    ax.plot(angles, values)
    ax.fill(angles, values, alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontproperties="SimHei")
    ax.set_yticklabels([])
    _plt.tight_layout()
    _plt.savefig(path, dpi=150)
    _plt.close()


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def run_five_forces(**kwargs):
    cfg = Config(**kwargs)
    evidence_root = Path(cfg.evidence_root)
    if not evidence_root.is_absolute():
        evidence_root = resolve_project_path(evidence_root)
    context = read_evidence(evidence_root, debug=cfg.debug)

    # save raw reasoning
    out_path = Path(cfg.output_file).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reasoning_path = out_path.with_name(f"{out_path.stem}_reasoning.txt")
    reasoning_path.write_text(context, encoding="utf-8")

    pipe = build_pipeline(cfg)

    prompt = SCORE_PROMPT.format(industry=cfg.industry, context=context[:4000])

    js: Optional[dict] = None
    last_reason = "initial state"
    for attempt in range(cfg.max_retry):
        temp = cfg.temperature + 0.2 * attempt  # 温度递增
        gen = pipe(prompt, temperature=temp, top_p=0.7)[0]["generated_text"]
        js_candidate = parse_json(gen, cfg.debug)
        ok, reason = validate_scores(js_candidate)
        if cfg.debug:
            print(f"[DEBUG] attempt {attempt+1}:", reason)
        if ok:
            js = js_candidate
            break
        last_reason = reason
    else:
        raise ValueError(f"Model failed to produce valid score JSON: {last_reason}")

    assert js is not None  # mypy appeasement;逻辑上不会为空
    js["industry"] = cfg.industry
    out_path.write_text(json.dumps(js, ensure_ascii=False, indent=2), encoding="utf-8")

    if cfg.plot_radar:
        radar_path = out_path.with_name(f"{out_path.stem}_radar.png")
        save_radar(js, radar_path)

    if cfg.debug:
        print("[INFO] saved", out_path, "and", reasoning_path)
    return js


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser("Porter Five‑Forces scorer (rev‑13.1)")
    p.add_argument("--industry", default=DOMAIN.industry)
    p.add_argument("--evidence_root", default=DOMAIN.support_dir)
    p.add_argument("--output_file", default=DOMAIN.forces_file)
    p.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache_dir", default="../cache")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--debug", default=True)
    p.add_argument("--no_plot", action="store_true")
    p.add_argument("--max_retry", type=int, default=3)
    args = p.parse_args()

    run_five_forces(
        evidence_root=args.evidence_root,
        output_file=args.output_file,
        industry=args.industry,
        model=args.model,
        device=args.device,
        cache_dir=args.cache_dir,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        debug=args.debug,
        plot_radar=not args.no_plot,
        max_retry=args.max_retry,
    )
