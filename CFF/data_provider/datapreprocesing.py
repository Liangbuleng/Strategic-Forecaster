from __future__ import annotations
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from CFF.utils.timefeatures import time_features
from typing import Tuple, Union, Optional

__all__ = [
    "Dataset_raw_data",
    "Dataset_vmd_data_month",
    "data_provider",
]

# -----------------------------------------------------------------------------
# 共用滑动窗口 Mixin
# -----------------------------------------------------------------------------
class _SlidingWindowMixin:
    """封装滑动窗口索引逻辑，支持单/多变量两种模式。"""

    # ------- 计算列索引 & 起始行号 -------
    def _calc_indices(self, index: int) -> Tuple[Union[int, slice], int]:
        if self.features == "M":
            feat_id: Union[int, slice] = slice(None)      # 多变量一次性加载全部列
            s_begin = index                               # index 即时间维起点
        else:                                            # 单变量：flatten 变量维后索引
            feat_id = index // self.tot_len              # 第几列
            s_begin = index % self.tot_len               # 该列窗口起点
        return feat_id, s_begin

    # -------------------------------------
    def __getitem__(self, index: int):
        feat_id, s_begin = self._calc_indices(index)
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end, feat_id]
        seq_y = self.data_y[r_begin:r_end, feat_id]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        to_tensor = lambda a: torch.as_tensor(a, dtype=torch.float32)
        # -------- 新增：返回预测行号 & 列索引 --------
        global_row_tensor = torch.tensor(s_begin + self.seq_len, dtype=torch.long)
        col_id_tensor: torch.Tensor
        if self.features == "M":
            # 多变量模式交由模型内部根据展平成 N 份后自行推断，此处填占位符 -1
            col_id_tensor = torch.tensor(-1, dtype=torch.long)
        else:
            col_id_tensor = torch.tensor(feat_id, dtype=torch.long)

        if self.baseline_df is None:
            # 向后兼容：依旧输出 4‑tuple
            return (
                to_tensor(seq_x),
                to_tensor(seq_y),
                to_tensor(seq_x_mark),
                to_tensor(seq_y_mark),
            )
        else:
            # 向前端模型传递索引信息
            return (
                to_tensor(seq_x),
                to_tensor(seq_y),
                to_tensor(seq_x_mark),
                to_tensor(seq_y_mark),
                global_row_tensor,
                col_id_tensor,
            )

    # ------------------------------
    def __len__(self):
        base = self.tot_len
        return base if self.features == "M" else base * self.enc_in

# -----------------------------------------------------------------------------
# Dataset_raw_data
# -----------------------------------------------------------------------------
class Dataset_raw_data(_SlidingWindowMixin, Dataset):
    """加载原始 CSV 数据（第一列必须是日期）。"""

    def __init__(
        self,
        root_path: str,
        flag: str = "train",
        size: Optional[Tuple[int, int, int]] = None,
        *,
        features: str = "M",
        data_path: str = "rawdata.csv",
        target: str = "OT",
        scale: bool = False,
        timeenc: int = 0,
        freq: str = "w",
        percent: int = 100,
        baseline_df: Optional[pd.DataFrame] = None,
    ):
        size = size or (48, 4, 4)
        self.seq_len, self.label_len, self.pred_len = size
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent
        self.baseline_df = baseline_df  # 可为 None

        self.root_path, self.data_path = root_path, data_path
        self._read_data()

    # ------------------------------ 关键：动态划分 -----------------------------
    def _dynamic_split(self, N: int):
        min_len = self.seq_len + self.pred_len  # 形成 1 个样本所需长度

        # 测试集区间（优先保证）
        test_end = N  # 以整条序列结尾作为测试终点
        test_start = max(0, test_end - min_len)  # 往前推一个窗口长度

        # 验证集区间，与测试集重叠 1 个时间步
        val_end = test_end - 1  # 仅向前 1 步
        val_start = max(0, val_end - min_len)

        # 剩余部分给训练集
        train_end = val_start

        # 若训练集不足 1 个窗口，向前扩展（必要时与 val 重叠）
        if train_end < min_len:
            deficit = min_len - train_end
            val_start = max(0, val_start - deficit)
            train_end = val_start
        if train_end < min_len:
            train_end = min_len  # 与 val 重叠

        # 最终边界安全裁剪
        train_end = max(min_len, min(train_end, N))
        val_start = max(0, val_start)

        return train_end, val_start, val_end, test_start, test_end

    # -------------------------------------------------------------------------
    def _read_data(self):
        scaler = StandardScaler()
        df = pd.read_csv(os.path.join(self.root_path, self.data_path))
        num_cols = df.select_dtypes(np.number).columns
        df[num_cols] = df[num_cols].astype(np.float32)

        N = len(df)
        train_end, val_start, val_end, test_start, test_end = self._dynamic_split(N)

        if self.set_type == 0:  # train
            b1, b2 = 0, train_end
            b2 = (b2 - self.seq_len) * self.percent // 100 + self.seq_len if b2 > self.seq_len else b2
        elif self.set_type == 1:  # val
            b1, b2 = val_start, val_end
        else:  # test
            b1, b2 = test_start, test_end

        df_data = df[df.columns[1:]] if self.features == "M" else df[[self.target]]
        data = scaler.fit_transform(df_data.values) if self.scale else df_data.values

        stamp = df[["date"]][b1:b2].copy()
        stamp["date"] = pd.to_datetime(stamp["date"])
        if self.timeenc == 0:
            stamp = stamp.assign(
                month=stamp.date.dt.month,
                day=stamp.date.dt.day,
                weekday=stamp.date.dt.weekday,
                hour=stamp.date.dt.hour,
            ).drop(columns="date").to_numpy(dtype=np.float32)
        else:
            stamp = time_features(pd.DatetimeIndex(stamp["date"]), freq=self.freq).T.astype(np.float32)

        self.data_x = data[b1:b2]
        self.data_y = data[b1:b2]
        self.data_stamp = stamp
        self.enc_in = self.data_x.shape[1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

# -----------------------------------------------------------------------------
# Dataset_vmd_data_month —— 若需 baseline，可同理传入 baseline_df
# -----------------------------------------------------------------------------
class Dataset_vmd_data_month(_SlidingWindowMixin, Dataset):
    """加载 VMD 分解后的月度数据。"""

    def __init__(
        self,
        root_path: str,
        flag: str = "train",
        size: Optional[Tuple[int, int, int]] = None,
        *,
        features: str = "M",
        data_path: str = "vmd_data_month.csv",
        target: str = "OT",
        scale: bool = False,
        timeenc: int = 0,
        freq: str = "m",
        percent: int = 100,
        baseline_df: Optional[pd.DataFrame] = None,
    ):
        size = size or (12, 1, 1)
        self.seq_len, self.label_len, self.pred_len = size
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent
        self.baseline_df = baseline_df

        self.root_path, self.data_path = root_path, data_path
        self._read_data()

    def _dynamic_split(self, N: int):
        min_len = self.seq_len + self.pred_len
        test_end = N
        test_start = max(0, test_end - min_len)
        val_end = test_start
        val_start = max(0, val_end - min_len)
        train_end = val_start
        if train_end < min_len:
            deficit = min_len - train_end
            val_start = max(0, val_start - deficit)
            train_end = val_start
        if train_end < min_len:
            train_end = min_len
        train_end = max(min_len, min(train_end, N))
        val_start = max(0, val_start)
        return train_end, val_start, val_end, test_start, test_end

    def _read_data(self):
        scaler = StandardScaler()
        df = pd.read_csv(os.path.join(self.root_path, self.data_path))
        num_cols = df.select_dtypes(np.number).columns
        df[num_cols] = df[num_cols].astype(np.float32)

        N = len(df)
        train_end, val_start, val_end, test_start, test_end = self._dynamic_split(N)
        if self.set_type == 0:
            b1, b2 = 0, train_end
            b2 = (b2 - self.seq_len) * self.percent // 100 + self.seq_len if b2 > self.seq_len else b2
        elif self.set_type == 1:
            b1, b2 = val_start, val_end
        else:
            b1, b2 = test_start, test_end

        df_data = df[df.columns[1:]] if self.features == "M" else df[[self.target]]
        data = scaler.fit_transform(df_data.values) if self.scale else df_data.values

        stamp = df[["date"]][b1:b2].copy()
        stamp["date"] = pd.to_datetime(stamp["date"])
        if self.timeenc == 0:
            stamp = stamp.assign(
                month=stamp.date.dt.month,
                day=stamp.date.dt.day,
                weekday=stamp.date.dt.weekday,
                hour=stamp.date.dt.hour,
            ).drop(columns="date").to_numpy(dtype=np.float32)
        else:
            stamp = time_features(pd.DatetimeIndex(stamp["date"]), freq=self.freq).T.astype(np.float32)

        self.data_x = data[b1:b2]
        self.data_y = data[b1:b2]
        self.data_stamp = stamp
        self.enc_in = self.data_x.shape[1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

# -----------------------------------------------------------------------------
# 数据工厂：兼容 baseline_df
# -----------------------------------------------------------------------------
_DATASETS = {
    "raw_data": Dataset_raw_data,
    "vmd_data_month": Dataset_vmd_data_month,
}

def data_provider(args, flag: str, *, baseline_df: Optional[pd.DataFrame] = None):
    """根据 flag 返回 (dataset, dataloader)。可额外注入 baseline_df。"""
    assert flag in {"train", "val", "test"}, "flag 必须是 train/val/test"
    if args.data not in _DATASETS:
        raise ValueError(f"不支持的数据集类型: {args.data}，请选择 {list(_DATASETS)}")

    DatasetCls = _DATASETS[args.data]
    timeenc = 0 if args.embed != "timeF" else 1
    shuffle = flag == "train"

    dataset = DatasetCls(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=args.freq,
        percent=args.percent,
        baseline_df=baseline_df,
    )

    drop_last = shuffle and len(dataset) >= args.batch_size
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        drop_last=drop_last,
    )
    return dataset, loader
