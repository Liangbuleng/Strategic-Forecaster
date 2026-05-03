import numpy as np
import torch
import matplotlib.pyplot as plt
import shutil
from tqdm import tqdm
import csv
import os
from utils.spike_utils import make_spike_label, spike_bce

plt.switch_backend('agg')

def safe_div(num: float, denom: int) -> float:
    return num / denom if denom > 0 else float("nan")

def adjust_learning_rate(accelerator, optimizer, scheduler, epoch, args, printout=True):
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'type3':
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    elif args.lradj == 'PEMS':
        lr_adjust = {epoch: args.learning_rate * (0.95 ** (epoch // 1))}
    elif args.lradj == 'TST':
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}
    elif args.lradj == 'constant':
        lr_adjust = {epoch: args.learning_rate}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        if printout:
            if accelerator is not None:
                accelerator.print('Updating learning rate to {}'.format(lr))
            else:
                print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, accelerator=None, patience=7, verbose=False, delta=0, save_mode=True):
        self.accelerator = accelerator
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.save_mode = save_mode

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            if self.save_mode:
                self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.accelerator is None:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            else:
                self.accelerator.print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            if self.save_mode:
                self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            if self.accelerator is not None:
                self.accelerator.print(
                    f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
            else:
                print(
                    f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')

        if self.accelerator is not None:
            model = self.accelerator.unwrap_model(model)
            torch.save(model.state_dict(), path + '/' + 'checkpoint')
        else:
            torch.save(model.state_dict(), path + '/' + 'checkpoint')
        self.val_loss_min = val_loss


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean

def adjustment(gt, pred):
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, 0, -1):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return gt, pred


def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)


def del_files(dir_path):
    shutil.rmtree(dir_path)


# ───────────────── vali ──────────────────────────────────────────────
def vali(args, accelerator, model, vali_data, vali_loader,
         criterion, mae_metric):

    import math
    model.eval()
    jmse = jmae = pmse = pmae = seen = 0.

    with torch.no_grad():
        for data in vali_loader:
            # ---------- 解包 4-tuple / 6-tuple ----------
            if len(data) == 4:
                batch_x, batch_y, batch_x_mark, batch_y_mark = data
                global_row_idx = col_id = None
            else:
                (batch_x, batch_y, batch_x_mark, batch_y_mark,
                 global_row_idx, col_id) = data
            # -------------------------------------------
            batch_x, batch_y = accelerator.prepare(batch_x, batch_y)
            batch_x_mark, batch_y_mark = accelerator.prepare(batch_x_mark, batch_y_mark)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :])
            out = model(batch_x, batch_x_mark,
                        dec_inp, batch_y_mark,
                        global_row_idx, col_id)

            # ---------- 安全解包 ----------
            if args.enable_spike and isinstance(out, tuple):
                pred, spike_prob = out
            else:
                pred = out if not isinstance(out, tuple) else out[0]
                spike_prob = None
            # -------------------------------------------

            f_dim = -1 if args.features == 'MS' else 0
            pred   = pred[:, -args.pred_len:, f_dim:]
            target = batch_y[:, -args.pred_len:, f_dim:]

            # 纯误差
            mse = criterion(pred, target)
            mae = mae_metric(pred, target)

            # BCE
            loss_cls = 0.
            if args.enable_spike and spike_prob is not None:
                spike_gt = make_spike_label(batch_x[:, :, f_dim:], target,
                                            r=args.spike_thresh, k=args.spike_k)
                loss_cls = spike_bce(spike_prob, spike_gt)

            jmse += (mse + args.lambda_cls * loss_cls).item() * target.size(0)
            jmae += mae.item() * target.size(0)
            pmse += mse.item() * target.size(0)
            pmae += mae.item() * target.size(0)
            seen += target.size(0)

    joint_rmse = math.sqrt(jmse / seen)
    joint_mae  = jmae / seen
    pure_rmse  = math.sqrt(pmse / seen)
    pure_mae   = pmae / seen
    return joint_rmse, joint_mae, pure_rmse, pure_mae
# ─────────────────────────────────────────────────────────────────────


# ───────────────── test ──────────────────────────────────────────────
def test(args, accelerator, model, test_data, test_loader,
         criterion, mae_metric):
    import math
    model.eval()
    jmse = jmae = pmse = pmae = seen = 0.

    with torch.no_grad():
        for data in test_loader:
            # ---------- 解包 4-tuple / 6-tuple ----------
            if len(data) == 4:
                batch_x, batch_y, batch_x_mark, batch_y_mark = data
                global_row_idx = col_id = None
            else:
                (batch_x, batch_y, batch_x_mark, batch_y_mark,
                 global_row_idx, col_id) = data
            # -------------------------------------------
            batch_x, batch_y = accelerator.prepare(batch_x, batch_y)
            batch_x_mark, batch_y_mark = accelerator.prepare(batch_x_mark, batch_y_mark)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :])
            out = model(batch_x, batch_x_mark,
                        dec_inp, batch_y_mark,
                        global_row_idx, col_id)

            # ---------- 安全解包 ----------
            if args.enable_spike and isinstance(out, tuple):
                pred, spike_prob = out
            else:
                pred = out if not isinstance(out, tuple) else out[0]
                spike_prob = None
            # -------------------------------------------

            f_dim = -1 if args.features == 'MS' else 0
            pred = pred[:, -args.pred_len:, f_dim:]
            target = batch_y[:, -args.pred_len:, f_dim:]

            # 纯误差
            mse = criterion(pred, target)
            mae = mae_metric(pred, target)

            # BCE
            loss_cls = 0.
            if args.enable_spike and spike_prob is not None:
                spike_gt = make_spike_label(batch_x[:, :, f_dim:], target,
                                            r=args.spike_thresh, k=args.spike_k)
                loss_cls = spike_bce(spike_prob, spike_gt)

            jmse += (mse + args.lambda_cls * loss_cls).item() * target.size(0)
            jmae += mae.item() * target.size(0)
            pmse += mse.item() * target.size(0)
            pmae += mae.item() * target.size(0)
            seen += target.size(0)

    joint_rmse = math.sqrt(jmse / seen)
    joint_mae = jmae / seen
    pure_rmse = math.sqrt(pmse / seen)
    pure_mae = pmae / seen
    return joint_rmse, joint_mae, pure_rmse, pure_mae
# ─────────────────────────────────────────────────────────────────────



def load_content(args):
    if 'ETT' in args.data:
        file = 'ETT'
    else:
        file = args.data
    with open('../_Dataset/prompt_bank/{0}.txt'.format(file), 'r') as f:
        content = f.read()
    return content


def log_epoch_metrics(
    epoch_idx: int,
    train_loss: float,
    vali_loss: float,
    test_mae:  float,
    test_rmse: float,
    save_dir: str = "save",
) -> None:
    """
    将本轮训练的 MAE / RMSE 记录到 save/epoch_metrics.csv
    若文件不存在则写入表头；否则按行追加
    """
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, "epoch_metrics.csv")

    need_header = not os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if need_header:
            writer.writerow(
                ["epoch", "train_loss", "vali_loss", "test_mae", "test_rmse"]
            )
        writer.writerow(
            [epoch_idx, train_loss, vali_loss, test_mae, test_rmse]
        )