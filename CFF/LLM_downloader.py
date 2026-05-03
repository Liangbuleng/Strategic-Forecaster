from huggingface_hub import snapshot_download

# 指定模型名称并创建专属子目录
model_name = "Qwen2.5-7B"
local_subdir = f"cache/models/{model_name}"  # 结构化路径

snapshot_download(
    repo_id="Qwen/Qwen2.5-7B",
    local_dir=local_subdir,  # 关键修改：指定子目录
    local_dir_use_symlinks=False,
    resume_download=True,
    endpoint="https://hf-mirror.com"
)