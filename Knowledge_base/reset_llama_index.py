import subprocess
import sys
import os

def run_cmd(cmd):
    print(f"\n执行命令: {' '.join(cmd)}")
    process = subprocess.run(cmd, capture_output=True, text=True)
    print(process.stdout)
    if process.returncode != 0:
        print(f"错误: {process.stderr}")
        return False
    return True

# 1. 卸载所有llama-index相关包
print("正在卸载所有llama-index相关包...")
run_cmd([sys.executable, "-m", "pip", "uninstall", "-y", "llama-index", "llama-index-core",
         "llama-index-llms-huggingface", "llama-index-llms-openai", "llama-index-llms-ollama",
         "llama-index-embeddings-huggingface", "llama-index-embeddings-langchain",
         "llama-index-vector-stores-qdrant", "llama-index-readers-file"])

# 2. 清理pip缓存
print("清理pip缓存...")
run_cmd([sys.executable, "-m", "pip", "cache", "purge"])

# 3. 安装已知兼容的版本
print("安装已知兼容的llama-index版本...")
run_cmd([sys.executable, "-m", "pip", "install", "llama-index==0.8.54"])
run_cmd([sys.executable, "-m", "pip", "install", "qdrant-client"])

# 4. 验证安装
print("\n验证安装:")
try:
    from llama_index import VectorStoreIndex, SimpleDirectoryReader
    from llama_index.llms.huggingface import HuggingFaceLLM
    from llama_index.llms import Ollama
    from llama_index.llms import OpenAILike
    print("✓ 验证成功! 所有关键模块都可以导入。")
except ImportError as e:
    print(f"× 验证失败: {e}")

print("\n安装完成。请使用已知兼容的导入路径。")