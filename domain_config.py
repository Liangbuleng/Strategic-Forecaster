from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError:  # Keep direct training usable even before deps are installed.
    yaml = None


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "_Config" / "config.yaml"


@dataclass
class DomainConfig:
    industry: str = "通用行业"
    topic: str = "sales forecasting"
    queries: list[str] = field(default_factory=lambda: ["sales", "market", "demand"])
    support_dir: str = "support"
    forces_file: str = "save/industry_forces.json"
    product_term: str = "Product"
    target_name: str = "Sales"


def _read_yaml(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        return {}
    if yaml is None:
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_domain_config(path: str | Path | None = None) -> DomainConfig:
    raw = _read_yaml(path)
    domain = raw.get("domain", {}) or {}
    rag = raw.get("rag", {}) or {}

    queries = domain.get("queries")
    if queries is None:
        queries = rag.get("queries")
    if isinstance(queries, str):
        queries = [x.strip() for x in queries.split(",") if x.strip()]
    if not queries:
        queries = DomainConfig().queries

    return DomainConfig(
        industry=str(domain.get("industry") or "通用行业"),
        topic=str(domain.get("topic") or "sales forecasting"),
        queries=[str(x) for x in queries],
        support_dir=str(domain.get("support_dir") or "support"),
        forces_file=str(domain.get("forces_file") or "save/industry_forces.json"),
        product_term=str(domain.get("product_term") or "Product"),
        target_name=str(domain.get("target_name") or "Sales"),
    )


def resolve_project_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value
