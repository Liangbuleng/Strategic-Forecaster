from math import sqrt
import json
from pathlib import Path
import torch
import torch.nn as nn
from peft import PeftModel
from scipy.stats import variation
from transformers import LlamaConfig, LlamaModel, LlamaTokenizer, GPT2Config, GPT2Model, GPT2Tokenizer, BertConfig, \
    BertModel, BertTokenizer, AutoTokenizer, AutoModelForCausalLM, AutoConfig, AutoModel
from layers.Embed import PatchEmbedding
import transformers
from layers.StandardNorm import Normalize
from typing import Optional
transformers.logging.set_verbosity_error()
from collections.abc import Mapping
import os
import sys
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from domain_config import get_domain_config

    TRENDS_FILE = Path(get_domain_config().forces_file)
except Exception:
    TRENDS_FILE = Path("save/industry_forces.json")

if TRENDS_FILE.exists():
    trend_data = json.loads(TRENDS_FILE.read_text(encoding="utf-8"))
else:
    trend_data = []


def trends_to_text(forces_json: Mapping,
                            include_rationale: bool = False) -> str:
        if not isinstance(forces_json, Mapping):
            raise TypeError("five_forces_to_text 仅接受 dict 或 Mapping 类型")

        # 0) 行业名称
        industry = (forces_json.get("industry")
                    or forces_json.get("sector")
                    or "").strip()

        # 1) 键别名 → 统一到标准名称
        aliases = {
            "threat_of_new_entrants": [
                "threat_of_new_entrants", "new_entrants_threat",
                "threat_new_entrants", "neo_competitors_threat"
            ],
            "bargaining_power_of_suppliers": [
                "bargaining_power_of_suppliers", "supplier_power",
                "suppliers_power", "power_suppliers"
            ],
            "bargaining_power_of_buyers": [
                "bargaining_power_of_buyers", "buyer_power",
                "buyers_power", "power_buyers"
            ],
            "threat_of_substitutes": [
                "threat_of_substitutes", "substitute_threat",
                "substitutes_threat"
            ],
            "competitive_rivalry": [
                "competitive_rivalry", "competitive_intensity",
                "industry_rivalry", "rivalry"
            ],
        }

        zh_name = {
            "threat_of_new_entrants": "新进入者威胁",
            "bargaining_power_of_suppliers": "供应商议价能力",
            "bargaining_power_of_buyers": "买方议价能力",
            "threat_of_substitutes": "替代品威胁",
            "competitive_rivalry": "行业竞争强度",
        }

        # 2) 数值 → 定性标签
        def qual(v) -> str:
            try:
                v = float(v)
            except (TypeError, ValueError):
                return str(v)
            if v < 34:
                return "较低"
            elif v < 67:
                return "中等"
            else:
                return "较高"

        def pick_value(std_key):
            """在别名列表里找到第一个出现的键并返回值"""
            for k in aliases[std_key]:
                if k in forces_json:
                    return forces_json[k]
            return None

        pieces = []
        for std_key in aliases:
            v = pick_value(std_key)
            if v is not None:
                pieces.append(f"{zh_name[std_key]}{qual(v)}（{v}）")

        # 3) 市场前景
        outlook_raw = forces_json.get("market_outlook")
        if outlook_raw:
            outlook_map = {
                "expand": "扩张",
                "stable": "稳定",
                "contract": "收缩",
                "shrink": "收缩",
            }
            outlook_cn = outlook_map.get(str(outlook_raw).lower(), outlook_raw)
            pieces.append(f"市场前景：{outlook_cn}")

        # 4) 可选：附加 rationale
        if include_rationale and "rationale" in forces_json:
            pieces.append(f"原因：{forces_json['rationale']}")

        prefix = f"{industry}行业：" if industry else ""
        return prefix + "；".join(pieces) + "。"


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class Model(nn.Module):

    def __init__(self, configs, patch_len=16, stride=8, baseline_df=None):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.d_ff = configs.d_ff
        self.top_k = 5
        self.d_llm = configs.llm_dim
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.baseline_df = baseline_df

        if configs.llm_model == 'LLAMA':
            # self.llama_config = LlamaConfig.from_pretrained('/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/')
            self.llama_config = AutoConfig.from_pretrained('unsloth/Llama-3.2-1B-Instruct', cache_dir = r'..\cache')
            self.llama_config.num_hidden_layers = configs.llm_layers
            self.llama_config.output_attentions = False
            self.llama_config.output_hidden_states = False
            try:
                self.llm_model = AutoModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    'unsloth/Llama-3.2-1B-Instruct',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.llama_config,
                    cache_dir = r'..\cache'
                    # load_in_4bit=True
                )
            except (AttributeError, OSError):  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = AutoModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    'unsloth/Llama-3.2-1B-Instruct',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.llama_config,
                    cache_dir = r'..\cache'
                    # load_in_4bit=True
                )
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    'unsloth/Llama-3.2-1B-Instruct',
                    trust_remote_code=True,
                    local_files_only=True,
                    cache_dir = r'..\cache'
                )
            except (AttributeError, OSError):  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Attempting to download them..")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    'unsloth/Llama-3.2-1B-Instruct',
                    trust_remote_code=True,
                    local_files_only=False,
                    cache_dir = r'..\cache'
                )
        elif configs.llm_model == 'Qwen':
            # self.llama_config = LlamaConfig.from_pretrained('/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/')
            self.llama_config = AutoConfig.from_pretrained('Qwen/Qwen2.5-1.5B', cache_dir = r'..\cache')
            self.llama_config.num_hidden_layers = configs.llm_layers
            self.llama_config.output_attentions = False
            self.llama_config.output_hidden_states = False
            try:
                self.llm_model = AutoModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    'Qwen/Qwen2.5-1.5B',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.llama_config,
                    cache_dir = r'..\cache'
                    # load_in_4bit=True
                )
            except (AttributeError, OSError):  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = AutoModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    'Qwen/Qwen2.5-1.5B',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.llama_config,
                    cache_dir = r'..\cache'
                    # load_in_4bit=True
                )
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    'Qwen/Qwen2.5-1.5B',
                    trust_remote_code=True,
                    local_files_only=True,
                    cache_dir = r'..\cache'
                )
            except (AttributeError, OSError):  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Attempting to download them..")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    'Qwen/Qwen2.5-1.5B',
                    trust_remote_code=True,
                    local_files_only=False,
                    cache_dir = r'..\cache'
                )
        elif configs.llm_model == 'Deepseek':
            # self.llama_config = LlamaConfig.from_pretrained('/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/')
            self.llama_config = AutoConfig.from_pretrained('deepseek-ai/DeepSeek-R1-Distill-Qwen-7B', cache_dir = r'..\cache')
            self.llama_config.num_hidden_layers = configs.llm_layers
            self.llama_config.output_attentions = False
            self.llama_config.output_hidden_states = False
            try:
                self.llm_model = AutoModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.llama_config,
                    cache_dir = r'..\cache',
                    force_download=False                    # load_in_4bit=True
                )
            except (AttributeError, OSError):  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = AutoModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.llama_config,
                    cache_dir = r'..\cache',
                    force_download=True
                    # load_in_4bit=True
                )
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
                    trust_remote_code=True,
                    local_files_only=True,
                    cache_dir = r'..\cache',
                    force_download=False
                )
            except (AttributeError, OSError):  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Attempting to download them..")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
                    trust_remote_code=True,
                    local_files_only=False,
                    cache_dir = r'..\cache',
                    force_download=True
                )

        elif configs.llm_model == 'Deepseek_S':
                # self.llama_config = LlamaConfig.from_pretrained('/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/')
                self.llama_config = AutoConfig.from_pretrained('deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B',
                                                               cache_dir=r'..\cache')
                self.llama_config.num_hidden_layers = configs.llm_layers
                self.llama_config.output_attentions = False
                self.llama_config.output_hidden_states = False
                try:
                    self.llm_model = AutoModel.from_pretrained(
                        # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                        'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.llama_config,
                        cache_dir=r'..\cache',
                        force_download=False  # load_in_4bit=True
                    )
                except (AttributeError, OSError):  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = AutoModel.from_pretrained(
                        # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                        'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.llama_config,
                        cache_dir=r'..\cache',
                        force_download=True
                        # load_in_4bit=True
                    )
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                        'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B',
                        trust_remote_code=True,
                        local_files_only=True,
                        cache_dir=r'..\cache',
                        force_download=True
                    )
                except (AttributeError, OSError):  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Attempting to download them..")
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                        'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B',
                        trust_remote_code=True,
                        local_files_only=False,
                        cache_dir=r'..\cache',
                        force_download=True
                    )
        elif configs.llm_model == 'Deepseek_14B':
            self.gpt2_config = GPT2Config.from_pretrained('deepseek-ai/DeepSeek-R1-Distill-Qwen-14B', cache_dir = r'..\cache')

            self.gpt2_config.num_hidden_layers = configs.llm_layers
            self.gpt2_config.output_attentions = False
            self.gpt2_config.output_hidden_states = False
            try:
                self.llm_model = GPT2Model.from_pretrained(
                    'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.gpt2_config,
                    cache_dir=r'..\cache'
                )
            except (AttributeError, OSError):  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = GPT2Model.from_pretrained(
                    'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.gpt2_config,
                    cache_dir=r'..\cache'
                )

            try:
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B',
                    trust_remote_code=True,
                    local_files_only=True,
                    cache_dir=r'..\cache'
                )
            except (AttributeError, OSError):  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Attempting to download them..")
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B',
                    trust_remote_code=True,
                    local_files_only=False,
                    cache_dir=r'..\cache'
                )
        elif configs.llm_model == 'GPT2':
            self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2', cache_dir = r'..\cache')

            self.gpt2_config.num_hidden_layers = configs.llm_layers
            self.gpt2_config.output_attentions = True
            self.gpt2_config.output_hidden_states = True
            try:
                self.llm_model = GPT2Model.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.gpt2_config,
                    cache_dir=r'..\cache'
                )
            except (AttributeError, OSError):  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = GPT2Model.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.gpt2_config,
                    cache_dir=r'..\cache'
                )

            try:
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=True,
                    cache_dir=r'..\cache'
                )
            except (AttributeError, OSError):  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Attempting to download them..")
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=False,
                    cache_dir=r'..\cache'
                )
        elif configs.llm_model == 'LLAMA_F':
            # 第一步：加载基座模型所需要的配置
            # (你可以使用 LlamaConfig.from_pretrained 也可以用 AutoConfig.from_pretrained)
            self.llama_config = AutoConfig.from_pretrained(
                'Qwen/Qwen2.5-1.5B',
                trust_remote_code=True,
                cache_dir=r'..\cache'
            )
            # 根据你的需求修改配置
            self.llama_config.num_hidden_layers = configs.llm_layers
            self.llama_config.output_attentions = True
            self.llama_config.output_hidden_states = True

            # 第二步：加载基座模型
            try:
                self.llm_model = AutoModel.from_pretrained(
                    'Qwen/Qwen2.5-1.5B',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.llama_config,
                    cache_dir=r'..\cache'
                    # load_in_4bit=True  # 如果你需要4bit量化可自行添加
                )
            except (AttributeError, OSError):
                print("Local base model files not found. Attempting to download...")
                self.llm_model = AutoModel.from_pretrained(
                    'Qwen/Qwen2.5-1.5B',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.llama_config,
                    cache_dir=r'..\cache'
                )

            # 第三步：加载 tokenizer
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    'Qwen/Qwen2.5-1.5B',
                    trust_remote_code=True,
                    local_files_only=True,
                    cache_dir=r'..\cache'
                )
            except (AttributeError, OSError):
                print("Local tokenizer files not found. Attempting to download them..")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    'Qwen/Qwen2.5-1.5B',
                    trust_remote_code=True,
                    local_files_only=False,
                    cache_dir=r'..\cache'
                )

            # 第四步：如果有微调后生成的 LoRA/PEFT Adapter，加载它
            adapter_path = r"F:\research\AI\fine tuning\finetune_qwen\checkpoint-1700"
            if os.path.exists(adapter_path):
                print(f"Loading LoRA adapter from: {adapter_path}")
                try:
                    self.llm_model = PeftModel.from_pretrained(
                        self.llm_model,
                        adapter_path
                    )
                except Exception as e:
                    print("Failed to load LoRA adapter:", e)
            else:
                print("No adapter found. Using the base model as-is.")

        else:
            raise Exception('LLM model is not defined')

        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            pad_token = '[PAD]'
            self.tokenizer.add_special_tokens({'pad_token': pad_token})
            self.tokenizer.pad_token = pad_token

        for param in self.llm_model.parameters():
            param.requires_grad = False

        if configs.prompt_domain:
            self.description = configs.content
        else:
            self.description = 'The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment.'

        self.dropout = nn.Dropout(configs.dropout)

        self.patch_embedding = PatchEmbedding(
            configs.d_model, self.patch_len, self.stride, configs.dropout)

        self.word_embeddings = self.llm_model.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]
        self.num_tokens = 1000
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)

        self.reprogramming_layer = ReprogrammingLayer(configs.d_model, configs.n_heads, self.d_ff, self.d_llm)

        self.patch_nums = int((configs.seq_len - self.patch_len) / self.stride + 2)
        self.head_nf = self.d_ff * self.patch_nums

        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.output_projection = FlattenHead(configs.enc_in, self.head_nf, self.pred_len,
                                                 head_dropout=configs.dropout)
        else:
            raise NotImplementedError

        self.normalize_layers = Normalize(configs.enc_in, affine=False)
        self.spike_head = nn.Sequential(nn.Linear(self.pred_len, 1),nn.Sigmoid())

    def forward(self,
                         x_enc: torch.Tensor,
                         x_mark_enc: torch.Tensor,
                         x_dec: torch.Tensor,
                         x_mark_dec: torch.Tensor,
                         global_row_idx: Optional[torch.Tensor] = None,
                         col_id: Optional[torch.Tensor] = None,
                         mask=None):
        """向后兼容：global_row_idx / col_id 可省略。"""
        if self.task_name in {"long_term_forecast", "short_term_forecast"}:
            pred_out, spike_prob = self.forecast(
                x_enc, x_mark_enc, x_dec, x_mark_dec,
                global_row_idx, col_id
            )
            # 只截取最后 pred_len 步的回归结果，分类概率保持 [B,1,C] 不动
            return pred_out[:, -self.pred_len:, :], spike_prob
        return None

    def forecast(self,
                          x_enc: torch.Tensor,
                          x_mark_enc: torch.Tensor,
                          x_dec: torch.Tensor,
                          x_mark_dec: torch.Tensor,
                          global_row_idx: Optional[torch.Tensor] = None,
                          col_id: Optional[torch.Tensor] = None):
        """若缺乏 baseline 索引，则不拼 baseline 字段。"""
        # --------- 归一化 & 展平变量维度 ----------
        x_enc = self.normalize_layers(x_enc, 'norm')
        B, T, N = x_enc.size()
        x_enc = x_enc.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)

        # ======== NEW: 把索引同步展开到 B × N ========
        if global_row_idx is not None:
            # (B,) → (B,1) → (B,N) → (B*N,)
            global_row_idx = global_row_idx.unsqueeze(1).repeat(1, N).reshape(-1)

        if col_id is not None:
            if col_id.numel() == 1 or torch.all(col_id == -1):
                # -1 占位或只有 1 个标量 ⇒ 按列号 0..N-1 展开
                col_id = torch.arange(N, device=x_enc.device) \
                    .unsqueeze(0).repeat(B, 1).reshape(-1)
            else:
                # 已经是 (B,) ⇒ 同样展开为 (B*N,)
                col_id = col_id.unsqueeze(1).repeat(1, N).reshape(-1)
        # ===========================================

        min_values = torch.min(x_enc, dim=1)[0]
        max_values = torch.max(x_enc, dim=1)[0]
        medians = torch.median(x_enc, dim=1).values
        variations = torch.var(x_enc, dim=1).values
        lags = self.calcute_lags(x_enc)
        trends = x_enc.diff(dim=1).sum(dim=1)

        # ------------------ Prompt 构造 -------------------------
        use_baseline = (self.baseline_df is not None and
                        global_row_idx is not None and col_id is not None)

        prompt_list = []
        for b in range(x_enc.shape[0]):
            # baseline
            if use_baseline:
                row = int(global_row_idx[b].item())
                col = int(col_id[b].item())
                try:
                    ref_val = float(self.baseline_df.iat[row, col])
                    baseline_fragment = f"Baseline forecast: {ref_val:.4f}; "
                except Exception:
                    baseline_fragment = ""
            else:
                baseline_fragment = ""

            # 其它统计量
            min_values_str = str(min_values[b].tolist()[0])
            max_values_str = str(max_values[b].tolist()[0])
            median_values_str = str(medians[b].tolist()[0]) # 中位数
            lags_values_str = str(lags[b].tolist())
            trend_fragment = f"External industry trends of future: {trends_to_text(trend_data)} "
            # f"{baseline_fragment}"
            prompt_list.append(
                f"<|start_prompt|>Dataset description: {self.description} "
                f"Task description: forecast the next {self.pred_len} steps; We need to be cautious when predicting products with long-term zero sales, and we must also be careful about sudden sales changes."
                f"{trend_fragment}"
                f"Input statistics: trend is {'upward' if trends[b] > 0 else 'downward'}, "
                f"min value {min_values_str}, "f"max value {max_values_str}, "f"median value {median_values_str} "
                f"top 5 lags are: {lags_values_str}<|<end_prompt>|>"
            )

        # -------------- 后续流程同原实现 -----------------------
        x_enc = x_enc.reshape(B, N, T).permute(0, 2, 1).contiguous()
        prompt_ids = self.tokenizer(prompt_list, return_tensors="pt", padding=True,
                                    truncation=True, max_length=2048).input_ids.to(x_enc.device)
        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt_ids)  # (B, Lp, d_llm)

        source_embeddings = self.mapping_layer(self.word_embeddings.permute(1, 0)).permute(1, 0)

        x_enc_flat = x_enc.permute(0, 2, 1).contiguous()
        enc_out, n_vars = self.patch_embedding(x_enc_flat)
        enc_out = self.reprogramming_layer(enc_out, source_embeddings, source_embeddings)
        enc_out = enc_out.to(prompt_embeddings.dtype)

        llama_enc_out = torch.cat([prompt_embeddings, enc_out], dim=1)

        dec_out = self.llm_model(inputs_embeds = llama_enc_out,
                                 output_attentions = False,
                                 output_hidden_states = False,
                                 use_cache = False
                                ).last_hidden_state
        dec_out = dec_out[:, :, :self.d_ff]

        dec_out = dec_out.reshape(-1, n_vars, dec_out.shape[-2], dec_out.shape[-1])
        dec_out = dec_out.permute(0, 1, 3, 2).contiguous()
        dec_out = self.output_projection(dec_out[:, :, :, -self.patch_nums:])  # [B, C, pred_len]
        pred = self.normalize_layers(dec_out, 'denorm')  # [B, C, pred_len]

        cls = self.spike_head(dec_out)  # [B, C, 1]  ← Linear(pred_len→1) 正常播到每个变量
        cls = cls.permute(0, 2, 1)  # [B, 1, C]  与 spike_gt 对齐
        return pred, cls

    def calcute_lags(self, x_enc):
        q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags


class ReprogrammingLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_llm=None, attention_dropout=0.1):
        super(ReprogrammingLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        source_embedding = self.key_projection(source_embedding).view(S, H, -1)
        value_embedding = self.value_projection(value_embedding).view(S, H, -1)

        out = self.reprogramming(target_embedding, source_embedding, value_embedding)

        out = out.reshape(B, L, -1)

        return self.out_projection(out)

    def reprogramming(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape

        scale = 1. / sqrt(E)

        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        reprogramming_embedding = torch.einsum("bhls,she->blhe", A, value_embedding)

        return reprogramming_embedding
