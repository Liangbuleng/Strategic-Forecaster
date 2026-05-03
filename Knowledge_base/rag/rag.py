### Loading the embedder

from llama_index import VectorStoreIndex, SimpleDirectoryReader
from llama_index import ServiceContext, StorageContext
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings import LangchainEmbedding
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
import qdrant_client
import yaml
import traceback
import sys


class RAG:
    def __init__(self, config_file, llm):
        self.config = config_file
        try:
            self.qdrant_client = qdrant_client.QdrantClient(
                url=self.config['qdrant_url']
            )
            print(f"成功连接Qdrant服务: {self.config['qdrant_url']}")
        except Exception as e:
            print(f"Qdrant客户端初始化错误: {e}")
            traceback.print_exc()
            raise
        self.llm = llm  # ollama llm

    def load_embedder(self):
        try:
            embed_model = LangchainEmbedding(
                HuggingFaceEmbeddings(model_name=self.config['embedding_model'])
            )
            print(f"成功加载embedding模型: {self.config['embedding_model']}")
            return embed_model
        except Exception as e:
            print(f"加载embedder失败: {e}")
            traceback.print_exc()
            raise

    def qdrant_index(self):
        try:
            print("开始构建Qdrant索引...")
            client = qdrant_client.QdrantClient(url=self.config["qdrant_url"])
            print(f"Qdrant客户端连接到: {self.config['qdrant_url']}")

            # 获取集合名称
            collection_name = self.config["collection_name"]
            print(f"使用集合: {collection_name}")

            qdrant_vector_store = QdrantVectorStore(
                client=client, collection_name=collection_name
            )
            print("成功创建QdrantVectorStore")

            service_context = ServiceContext.from_defaults(
                llm=self.llm,
                embed_model=self.load_embedder(),
                chunk_size=self.config["chunk_size"]
            )
            print(f"创建服务上下文成功，chunk_size={self.config['chunk_size']}")

            # 创建索引
            try:
                index = VectorStoreIndex.from_vector_store(
                    vector_store=qdrant_vector_store,
                    service_context=service_context
                )
                print("使用from_vector_store方法创建索引成功")
                return index
            except Exception as e:
                print(f"创建索引失败: {e}")
                raise
        except Exception as e:
            print(f"构建Qdrant索引失败: {e}")
            traceback.print_exc()
            raise