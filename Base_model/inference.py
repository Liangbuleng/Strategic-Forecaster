import os, json, pickle, argparse, sys
import torch, numpy as np, pandas as pd
from util import load_dataset, StandardScaler
from tqdm import tqdm

# ----------------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--model_path',  type=str, default=r'save/exp1_0_model.pth',
                    help='已训练好的整模型文件（torch.save(model, …)）')
parser.add_argument('--data_dir',    type=str, default='save',
                    help='train/val/test.npz 所在目录')
parser.add_argument('--batch_size',  type=int, default=1,
                    help='与训练保持一致即可')
parser.add_argument('--device',      type=str, default='cuda:0')
parser.add_argument('--out_file',    type=str, default=r'../support/prediction_full_timeline.xlsx')
args = parser.parse_args()

# ----------------------------------------------------------------------------------
# 确保能够 import 到保存时的模型类（例如 net.gtnet）
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(FILE_DIR)
for p in (FILE_DIR, PARENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from net import gtnet  # 保存整模型时引用的类（确保名称与训练时一致）
except Exception as e:
    # 不是致命错误，但如果随后加载报找不到类，需要检查这里的 import
    print(f"[Warn] 未能导入 net.gtnet: {e}")

device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

# 方式一（推荐，前提是你信任这个 checkpoint）：禁用安全模式
try:
    model = torch.load(args.model_path, map_location=device, weights_only=False)
except TypeError:
    # 兼容旧版 PyTorch（没有 weights_only 参数）
    model = torch.load(args.model_path, map_location=device)

# 如果你坚持使用安全模式（weights_only=True），可以改为以下写法（二选一）：
# from torch.serialization import add_safe_globals
# try:
#     add_safe_globals([gtnet])  # 允许反序列化 gtnet
# except Exception as e:
#     print(f"[Warn] add_safe_globals 失败: {e}")
# model = torch.load(args.model_path, map_location=device)  # 此时默认 weights_only=True

model.eval()

# ---------- 读取辅助信息 -----------------------------------------------------------
with open('save/num_kinds.txt') as f:          # 物料种类数
    num_kinds = int(f.read().strip())
with open('save/vmd_list.pkl', 'rb') as f:     # 每个物料对应的 IMF 数
    vmd_list = pickle.load(f)
vmd_per_kind = vmd_list[:num_kinds]            # 例如 [3,3,3,…]

num_nodes = sum(vmd_per_kind)                  # 预测节点总数

# ---------- 构造 DataLoader 并获得 scaler ----------------------------------------
data_dict = load_dataset(args.data_dir,
                         batch_size=args.batch_size,
                         valid_batch_size=args.batch_size,
                         test_batch_size=args.batch_size,
                         num_nodes=num_nodes)
scaler1   = data_dict['scaler1']                                                  # 训练时保存的 StandardScaler

def run_inference(loader):
    """拿一个 DataLoaderM，返回 [样本数, num_nodes] 的还原后预测矩阵"""
    preds_all = []
    with torch.no_grad():
        for x, _ in tqdm(loader.get_iterator(), desc='inference', leave=False):
            xx = torch.Tensor(x).to(device).transpose(1, 3)      # [B, C, T, N]
            yy = model(xx).transpose(1, 3).reshape(xx.size(0), -1)             # [B, N]  (seq_out_len=1)
            preds_all.append(yy.cpu())
    preds_all = torch.cat(preds_all, dim=0)                      # [samples, N]
    preds_all = scaler1.inverse_transform(preds_all)             # log(x+1) 范围
    return preds_all.numpy()

# ---------- 三段数据依次推理 -------------------------------------------------------
pred_train = run_inference(data_dict['train_loader'])
pred_val   = run_inference(data_dict['val_loader'])
pred_test  = run_inference(data_dict['test_loader'])
pred_nodes = np.concatenate([pred_train, pred_val, pred_test], axis=0)  # [全部样本, N]

# ---------- IMF → 物料级聚合 ------------------------------------------------------
out_mat = np.zeros((pred_nodes.shape[0], num_kinds))
st = 0
for i, k in enumerate(vmd_per_kind):
    out_mat[:, i] = pred_nodes[:, st:st + k].sum(1)
    st += k

# ---------- 逆 log 变换 -----------------------------------------------------------
out_mat = np.exp(out_mat) - 1

# ---------- 对齐日期索引 ----------------------------------------------------------
df_real = pd.read_excel(r'save/real.xlsx')
dates   = pd.to_datetime(df_real.iloc[:, 0])      # 原始时间轴
date_idx = dates[-out_mat.shape[0]:]              # 取最后 N = 32 条
assert len(date_idx) == out_mat.shape[0]          # 双保险

material_cols = list(df_real.columns[1:1 + num_kinds])            # 物料名称
df_out = pd.DataFrame(out_mat, index=date_idx, columns=material_cols)
df_out.to_excel(args.out_file)
print(f"✅ 推理完成。结果已保存到  {args.out_file}")