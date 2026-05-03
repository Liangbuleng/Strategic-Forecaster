import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import sys
import yaml
import traceback
from pathlib import Path
from tqdm import tqdm
import subprocess
from importlib import util

# --- 依赖检查与安装 ---
required_packages = ["qdrant-client", "sentence-transformers", "pypdf2", "PyYAML"]
print("正在检查依赖...")
for package in required_packages:
    spec_name = package.replace("-", "_")
    if not util.find_spec(spec_name):
        print(f"未找到 {package}，正在安装...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✓ {package} 安装成功。")
        except subprocess.CalledProcessError as e:
            print(f"✗ 安装 {package} 失败: {e}\n请手动运行 'pip install {package}' 后再试。")
            sys.exit(1)

# --- 核心模块导入 ---
import qdrant_client
from sentence_transformers import SentenceTransformer
import PyPDF2
from qdrant_client.http.models import PointStruct


class DataProcessor:
    """一个专注于处理PDF、生成向量并存入Qdrant的类。"""

    def __init__(self, config):
        self.config = config
        self.client = None
        self.embed_model = None
        self.vector_size = None
        print(f"数据处理器已初始化，目标集合: '{config.get('collection_name', '未指定')}'")

    def _initialize_components(self):
        """初始化嵌入模型和Qdrant客户端。"""
        model_name = self.config['embedding_model']
        cache_path = self.config.get('model_cache_dir', '../cache')
        print(f"正在加载嵌入模型: '{model_name}' (缓存路径: '{cache_path}')...")
        self.embed_model = SentenceTransformer(model_name, cache_folder=cache_path)
        self.vector_size = self.embed_model.get_sentence_embedding_dimension()
        print(f"✓ 模型加载成功，向量维度: {self.vector_size}")

        qdrant_url = self.config["qdrant_url"]
        print(f"正在连接到Qdrant: {qdrant_url}...")
        self.client = qdrant_client.QdrantClient(url=qdrant_url)
        self.client.get_collections()
        print("✓ Qdrant连接成功。")

    def _recreate_qdrant_collection(self):
        """删除并重新创建Qdrant集合。"""
        collection_name = self.config["collection_name"]
        print(f"准备重建集合: '{collection_name}'")
        try:
            from qdrant_client.models import VectorParams, Distance
            self.client.recreate_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE)
            )
        except (ImportError, AttributeError):
            self.client.recreate_collection(
                collection_name=collection_name,
                vector_size=self.vector_size,
                distance="Cosine"
            )
        print("✓ 集合成功重建。")

    def _load_and_chunk_pdfs(self):
        """从目录加载PDF，提取文本并分块。"""
        data_path = Path(self.config["data_path"])
        chunk_size = self.config.get("chunk_size", 1000)
        print(f"扫描PDF目录: '{data_path}', 文本块大小: {chunk_size}")

        all_chunks, all_metadata = [], []
        pdf_files = list(data_path.glob("**/*.pdf"))
        if not pdf_files:
            print("警告: 在指定目录中未找到任何PDF文件。")
            return [], []

        for file_path in tqdm(pdf_files, desc="处理PDF文件"):
            try:
                with open(file_path, "rb") as f:
                    pdf_reader = PyPDF2.PdfReader(f)
                    full_text = "".join(page.extract_text() for page in pdf_reader.pages if page.extract_text())
                if not full_text.strip():
                    continue

                text_chunks = [full_text[i:i + chunk_size] for i in range(0, len(full_text), chunk_size)]
                for i, chunk in enumerate(text_chunks):
                    all_chunks.append(chunk)
                    all_metadata.append({"source": str(file_path.name), "chunk_index": i, "text": chunk})
            except Exception as e:
                print(f"✗ 处理文件 '{file_path.name}' 失败: {e}")

        print(f"总计从 {len(pdf_files)} 个文件中生成了 {len(all_chunks)} 个文本块。")
        return all_chunks, all_metadata

    def run_ingestion(self):
        """执行完整的数据处理和入库流程，包含分批上传。"""
        try:
            self._initialize_components()
            self._recreate_qdrant_collection()

            chunks, metadata = self._load_and_chunk_pdfs()
            if not chunks:
                print("没有可处理的数据，任务结束。")
                return

            print("开始为所有文本块生成向量...")
            vectors = self.embed_model.encode(chunks, batch_size=32, show_progress_bar=True)
            print("✓ 向量生成完毕。")

            print("开始将数据分批上传至Qdrant...")

            # ======================= 主要修复点 =======================
            # 定义一个安全的上传批次大小，以避免超出服务器负载限制
            upload_batch_size = 256  # 可以根据实际情况调整，256通常是一个非常安全的值

            # 循环遍历所有数据，一次处理一个批次
            for i in tqdm(range(0, len(vectors), upload_batch_size), desc="分批上传数据"):
                start_idx = i
                end_idx = min(i + upload_batch_size, len(vectors))

                # 为当前批次创建 PointStruct 对象
                batch_points = [
                    PointStruct(
                        id=start_idx + j,
                        vector=vectors[start_idx + j],
                        payload=metadata[start_idx + j]
                    )
                    for j in range(end_idx - start_idx)
                ]

                # 上传当前的小批次
                self.client.upsert(
                    collection_name=self.config["collection_name"],
                    points=batch_points,
                    wait=True
                )
            # ========================================================

            print(f"✓ 数据处理完成！成功上传 {len(vectors)} 个向量至集合 '{self.config['collection_name']}'。")

        except Exception as e:
            print(f"\n✗ 数据处理过程中发生严重错误: {e}")
            traceback.print_exc()


def main():
    """主执行函数"""
    config_path = Path(__file__).parent.parent / "config.yml"
    print(f"正在从 '{config_path}' 加载配置...")

    if not config_path.exists():
        print(f"✗ 错误: 配置文件 '{config_path}' 不存在！")
        sys.exit(1)

    with open(config_path, "r", encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if 'model_cache_dir' not in config:
        config['model_cache_dir'] = '../cache'
        print(
            f"提示: 可在config.yml中设置'model_cache_dir'来指定模型缓存路径。当前使用默认值: '{config['model_cache_dir']}'")

    processor = DataProcessor(config)
    processor.run_ingestion()


if __name__ == "__main__":
    main()