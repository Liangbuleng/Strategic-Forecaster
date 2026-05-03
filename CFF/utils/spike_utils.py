import torch, torch.nn.functional as F

def make_spike_label(hist: torch.Tensor,
                     future: torch.Tensor,
                     r: float = 2.0,
                     k: int = 3):
    """
    hist:  [B, seq_len, C] —— 编码器窗口（已 standard-scale）
    future:[B, pred_len, C] —— 解码器真值
    return:[B, 1, C]        —— 只取 t+1 的 label
    label(i,j)=1 ↔ future(i,0,j) > r·mean(hist(i,-k:,j))
    """
    base = hist[:, -k:, :].mean(1)
    first = future[:, 0, :]
    return (first > r * base).float().unsqueeze(1)   # [B,1,C]

def spike_bce(prob, target):
    # prob/target shape: [B,1,C]
    return F.binary_cross_entropy(prob, target)
