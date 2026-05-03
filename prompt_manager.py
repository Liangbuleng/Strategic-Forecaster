"""
集中管理所有AI Agent的Prompt模板
支持YAML配置文件、模板变量替换、默认值处理等
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class PromptManager:
    """Prompt模板管理器"""

    def __init__(self, config_path: str = "../_Config/prompt.yaml"):
        self.config_path = Path(config_path)
        self._prompts: Dict[str, Any] = {}
        self._load_prompts()

    def _load_prompts(self):
        """加载prompt配置文件"""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    self._prompts = yaml.safe_load(f) or {}
                logger.info(f"✅ 已加载prompt配置: {self.config_path}")
            else:
                logger.warning(f"⚠️ Prompt配置文件不存在: {self.config_path}")
                self._prompts = {}
        except Exception as e:
            logger.error(f"❌ 加载prompt配置失败: {e}")
            self._prompts = {}

    def reload(self):
        """重新加载配置文件"""
        self._load_prompts()

    def get_prompt(self, agent_name: str, prompt_name: str, default: str = "") -> str:
        """
        获取指定的prompt模板

        Args:
            agent_name: agent名称，如 'report_agent'
            prompt_name: prompt名称，如 'five_forces'
            default: 默认值，当找不到时返回

        Returns:
            prompt模板字符串
        """
        try:
            return self._prompts.get(agent_name, {}).get(prompt_name, default)
        except Exception as e:
            logger.warning(f"获取prompt失败 {agent_name}.{prompt_name}: {e}")
            return default

    def format_prompt(self, agent_name: str, prompt_name: str, **kwargs) -> str:
        """
        获取并格式化prompt模板

        Args:
            agent_name: agent名称
            prompt_name: prompt名称
            **kwargs: 模板变量

        Returns:
            格式化后的prompt
        """
        template = self.get_prompt(agent_name, prompt_name)
        if not template:
            raise ValueError(f"未找到prompt模板: {agent_name}.{prompt_name}")

        try:
            return template.format(**kwargs)
        except KeyError as e:
            missing_var = str(e).strip("'")
            raise ValueError(f"prompt模板缺少变量 {missing_var}: {agent_name}.{prompt_name}")

    def list_prompts(self) -> Dict[str, list]:
        """列出所有可用的prompts"""
        result = {}
        for agent_name, prompts in self._prompts.items():
            if isinstance(prompts, dict):
                result[agent_name] = list(prompts.keys())
            else:
                result[agent_name] = ['(非字典结构)']
        return result

    def set_prompt(self, agent_name: str, prompt_name: str, content: str):
        """动态设置prompt（仅内存中，不保存到文件）"""
        if agent_name not in self._prompts:
            self._prompts[agent_name] = {}
        self._prompts[agent_name][prompt_name] = content

    def save_prompts(self, output_path: Optional[str] = None):
        """保存当前prompts到文件"""
        save_path = Path(output_path) if output_path else self.config_path
        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                yaml.dump(self._prompts, f, ensure_ascii=False, indent=2, sort_keys=False)
            logger.info(f"✅ Prompts已保存到: {save_path}")
        except Exception as e:
            logger.error(f"❌ 保存prompts失败: {e}")


# 全局实例
prompt_manager = PromptManager()


# 便捷函数
def get_prompt(agent_name: str, prompt_name: str, default: str = "") -> str:
    """便捷函数：获取prompt"""
    return prompt_manager.get_prompt(agent_name, prompt_name, default)


def format_prompt(agent_name: str, prompt_name: str, **kwargs) -> str:
    """便捷函数：格式化prompt"""
    return prompt_manager.format_prompt(agent_name, prompt_name, **kwargs)


def reload_prompts():
    """便捷函数：重新加载配置"""
    prompt_manager.reload()
