from __future__ import annotations
import os, sys, json, time, subprocess, textwrap
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from prompt_manager import *

# --------------------------- 路径与环境 ---------------------------
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "cache"))
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")

# --------------------------- 解析 YAML ---------------------------
try:
    import yaml
except Exception:
    raise SystemExit("请先安装 pyyaml: pip install pyyaml")

@dataclass
class StageSwitch:
    base_model: bool = True
    knowledge_base: bool = True
    summary_agent: bool = True
    report_agent: bool = True
    train: bool = True

@dataclass
class AgentCfg:
    model: str
    device: Optional[str] = None
    cache_dir: Optional[str] = None
    max_new_tokens: int = 256
    temperature: float = 0.7
    prompt_template: Optional[str] = None

@dataclass
class TrainCfg:
    script: str = "run_main_new.py"
    args: Dict[str, Any] = field(default_factory=dict)

@dataclass
class PathCfg:
    base_model_dir: str = "Base_model"
    knowledge_base_dir: str = "Knowledge_base"
    cff_dir: str = "CFF"
    save_dir: str = "save"
    cache_dir: str = "cache"
    report_out: str = ""
    evidence_root: str = "support"
    data_dir: str = "_Dataset"

@dataclass
class PipelineCfg:
    paths: PathCfg
    switches: StageSwitch
    train: TrainCfg
    summary_agent: AgentCfg
    report_agent: AgentCfg
    domain: Dict[str, Any] = field(default_factory=dict)
    five_forces: Dict[str, Any] = field(default_factory=dict)
    report: Dict[str, Any] = field(default_factory=dict)

# --------------------------- 工具函数 ---------------------------

def _run(cmd: list[str], env: Optional[dict] = None, cwd: Optional[str | Path] = None):
    """在指定工作目录下执行命令"""
    print(f"\n[RUN] {' '.join(cmd)} (cwd: {cwd or 'current'})")
    proc = subprocess.Popen(cmd, env=env or os.environ.copy(), cwd=str(cwd) if cwd else None)
    proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"命令执行失败 (returncode={proc.returncode}): {' '.join(cmd)}")


def _append_cli_args(cli: list[str], args: Dict[str, Any]):
    for k, v in (args or {}).items():
        if v is None:
            continue
        flag = f"--{k.replace('_', '-')}"
        if isinstance(v, bool):
            if v:
                cli.append(flag)
        elif isinstance(v, list):
            cli.append(flag)
            cli.extend(str(x) for x in v)
        else:
            cli.extend([flag, str(v)])


def _project_relative(path_value: str | Path) -> str:
    path = Path(path_value)
    return str(path if path.is_absolute() else PROJECT_ROOT / path)

# --------------------------- 阶段 1：Base_model/final ---------------------------

def run_base_model(cfg: PipelineCfg):
    """执行 Base_model 中的 final.py 脚本"""
    base_model_path = PROJECT_ROOT / cfg.paths.base_model_dir
    final_script = base_model_path / "final.py"
    if not final_script.exists():
        raise FileNotFoundError(f"未找到 Base_model 中的脚本: {final_script}")

    print(f"[BaseModel] 执行基础模型脚本: {final_script}")
    _run([sys.executable, str(final_script)], cwd=base_model_path)

# --------------------------- 阶段 2：Knowledge_base/app.py ---------------------------

def run_knowledge_base(cfg: PipelineCfg):
    """执行 Knowledge_base 中的 app.py"""
    kb_path = PROJECT_ROOT / cfg.paths.knowledge_base_dir
    app_script = kb_path / "app.py"
    if not app_script.exists():
        raise FileNotFoundError(f"未找到 Knowledge_base 中的脚本: {app_script}")

    print(f"[KnowledgeBase] 执行知识库构建: {app_script}")
    cli = [sys.executable, str(app_script)]
    domain = cfg.domain or {}
    if domain.get("industry"):
        cli.extend(["--industry", str(domain["industry"])])
    if domain.get("support_dir"):
        cli.extend(["--support-dir", _project_relative(domain["support_dir"])])
    if domain.get("queries"):
        cli.extend(["--queries", json.dumps(domain["queries"], ensure_ascii=False)])
    _run(cli, cwd=kb_path)

# --------------------------- 阶段 3：CFF/summary_agent ---------------------------

def run_summary_agent(cfg: PipelineCfg):
    """执行 CFF 中的 summary_agent.py"""
    cff_path = PROJECT_ROOT / cfg.paths.cff_dir
    summary_script = cff_path / "summary_agent_updated.py"
    if not summary_script.exists():
        raise FileNotFoundError(f"未找到 CFF 中的脚本: {summary_script}")

    print(f"[SummaryAgent] 执行摘要代理: {summary_script}")
    cli = [sys.executable, str(summary_script)]
    domain = cfg.domain or {}
    if domain.get("industry"):
        cli.extend(["--industry", str(domain["industry"])])
    if domain.get("support_dir"):
        cli.extend(["--evidence_root", _project_relative(domain["support_dir"])])
    cli.extend(["--output_file", str(cfg.five_forces.get("output_file") or domain.get("forces_file") or "save/industry_forces.json")])
    if cfg.summary_agent.model:
        cli.extend(["--model", cfg.summary_agent.model])
    if cfg.summary_agent.device:
        cli.extend(["--device", cfg.summary_agent.device])
    if cfg.summary_agent.cache_dir:
        cli.extend(["--cache_dir", cfg.summary_agent.cache_dir])
    cli.extend(["--max_new_tokens", str(cfg.summary_agent.max_new_tokens)])
    cli.extend(["--temperature", str(cfg.summary_agent.temperature)])
    cli.extend(["--max_retry", str(cfg.five_forces.get("max_retry", 3))])
    if not cfg.five_forces.get("plot_radar", True):
        cli.append("--no_plot")
    _append_cli_args(cli, cfg.five_forces.get("args", {}))
    _run(cli, cwd=cff_path)

# --------------------------- 阶段 4：CFF/report_agent ---------------------------

def run_report_agent(cfg: PipelineCfg):
    """执行 CFF 中的 report_agent.py"""
    cff_path = PROJECT_ROOT / cfg.paths.cff_dir
    report_script = cff_path / "report_agent_updated.py"
    if not report_script.exists():
        raise FileNotFoundError(f"未找到 CFF 中的脚本: {report_script}")

    print(f"[ReportAgent] 执行报告代理: {report_script}")
    cli = [sys.executable, str(report_script)]
    domain = cfg.domain or {}
    report = cfg.report or {}
    if domain.get("industry"):
        cli.extend(["--industry", str(domain["industry"])])
    if domain.get("topic"):
        cli.extend(["--topic", str(domain["topic"])])
    if domain.get("queries"):
        cli.append("--extra")
        cli.extend(str(x) for x in domain["queries"])
    if domain.get("support_dir"):
        cli.extend(["--support-dir", _project_relative(domain["support_dir"])])
    cli.extend(["--forces-file", str(report.get("five_json") or domain.get("forces_file") or "save/industry_forces.json")])
    cli.extend(["--forces-photo", str(report.get("five_img") or "save/industry_forces_radar.png")])
    cli.extend(["--result-photo", str(report.get("result_photo") or "save/next_step_prediction.png")])
    cli.extend(["--output", str(report.get("output_file") or "market_report.md")])
    if report.get("export_pdf") is not None:
        cli.extend(["--export-pdf", str(report.get("export_pdf") or "")])
    if cfg.report_agent.model:
        cli.extend(["--model-name", cfg.report_agent.model])
    if cfg.report_agent.device:
        cli.extend(["--device", cfg.report_agent.device])
    if cfg.report_agent.cache_dir:
        cli.extend(["--cache-dir", cfg.report_agent.cache_dir])
    cli.extend(["--max-new-tokens", str(cfg.report_agent.max_new_tokens)])
    cli.extend(["--temperature", str(cfg.report_agent.temperature)])
    _append_cli_args(cli, report.get("args", {}))
    _run(cli, cwd=cff_path)

# --------------------------- 阶段 5：CFF/run_main_new ---------------------------

def run_main_train(cfg: PipelineCfg):
    """执行 CFF 中的训练脚本"""
    cff_path = PROJECT_ROOT / cfg.paths.cff_dir
    train_script = cff_path / cfg.train.script
    if not train_script.exists():
        raise FileNotFoundError(f"未找到训练脚本: {train_script}")

    print(f"[MainTrain] 执行主训练脚本: {train_script}")
    cli = [sys.executable, str(train_script)]
    train_args = dict(cfg.train.args)
    domain = cfg.domain or {}
    train_args.setdefault("product_term", domain.get("product_term", "Product"))
    train_args.setdefault("target_name", domain.get("target_name", "Sales"))
    for k, v in train_args.items():
        flag = f"--{k}"
        if isinstance(v, bool):
            if v:
                cli.append(flag)
        else:
            cli.extend([flag, str(v)])

    _run(cli, cwd=cff_path)

# --------------------------- 主流程 ---------------------------

def load_cfg(path: str | Path) -> PipelineCfg:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    paths = PathCfg(**raw.get("paths", {}))
    switches = StageSwitch(**raw.get("switches", {}))
    train = TrainCfg(**raw.get("train", {}))
    summary_agent = AgentCfg(**raw.get("summary_agent", {}))
    report_agent = AgentCfg(**raw.get("report_agent", {}))
    return PipelineCfg(
        paths=paths,
        switches=switches,
        train=train,
        summary_agent=summary_agent,
        report_agent=report_agent,
        domain=raw.get("domain", {}) or {},
        five_forces=raw.get("five_forces", {}) or {},
        report=raw.get("report", {}) or {},
    )

def main():
    import argparse
    ap = argparse.ArgumentParser(description="项目自动化执行流水线")
    ap.add_argument("--config", default="_Config/config.yaml", help="指定 YAML 配置文件路径")
    args = ap.parse_args()

    cfg = load_cfg(args.config)

    # 保证关键目录存在
    Path(cfg.paths.save_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.paths.report_out).mkdir(parents=True, exist_ok=True)
    Path(cfg.paths.cache_dir).mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    if cfg.switches.base_model:
        print("\n=== 阶段 1: 执行 Base_model/final ===")
        run_base_model(cfg)
    else:
        print("\n=== 阶段 1: 跳过 Base_model/final ===")

    if cfg.switches.knowledge_base:
        print("\n=== 阶段 2: 执行 Knowledge_base/app.py ===")
        run_knowledge_base(cfg)
    else:
        print("\n=== 阶段 2: 跳过 Knowledge_base/app.py ===")

    if cfg.switches.summary_agent:
        print("\n=== 阶段 3: 执行 CFF/summary_agent.py ===")
        run_summary_agent(cfg)
    else:
        print("\n=== 阶段 3: 跳过 CFF/summary_agent.py ===")

    if cfg.switches.train:
        print("\n=== 阶段 4: 执行 CFF/run_main_new.py ===")
        run_main_train(cfg)
    else:
        print("\n=== 阶段 4: 跳过 CFF/run_main_new.py ===")

    if cfg.switches.report_agent:
        print("\n=== 阶段 4: 执行 CFF/report_agent.py ===")
        run_report_agent(cfg)
    else:
        print("\n=== 阶段 4: 跳过 CFF/report_agent.py ===")

    print(f"\n[PIPELINE DONE] 总耗时 {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
