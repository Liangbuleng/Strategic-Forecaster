import os
import sys
from pathlib import Path

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ['CURL_CA_BUNDLE'] = ''
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"
os.environ['HF_HOME'] = r'..\\cache'

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import argparse
import torch
torch.cuda.empty_cache()
from accelerate import Accelerator, DistributedDataParallelKwargs
from torch import nn, optim
from torch.optim import lr_scheduler
from tqdm import tqdm
from models import Autoformer, DLinear, TimeLLM
from data_provider.datapreprocesing import data_provider
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils.tools import del_files, EarlyStopping, adjust_learning_rate, vali, test, load_content, log_epoch_metrics
from utils.baseline_loader import load_baseline
from utils.spike_utils import make_spike_label, spike_bce
from domain_config import get_domain_config


DOMAIN = get_domain_config()



parser = argparse.ArgumentParser(description='Time-LLM')

fix_seed = 2021
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

# basic config
parser.add_argument('--task_name', type=str, required=False, default='long_term_forecast',
                    help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
parser.add_argument('--is_training', type=int, required=False, default=1, help='status')
parser.add_argument('--model_id', type=str, required=False, default='test', help='model id')
parser.add_argument('--model_comment', type=str, required=False, default='none', help='prefix when saving test results')
parser.add_argument('--model', type=str, required=False, default='TimeLLM',
                    help='model name, options: [Autoformer, DLinear]')
parser.add_argument('--seed', type=int, default=2021, help='random seed')

# data loader
parser.add_argument('--data', type=str, required=False, default='raw_data', help='dataset type')# raw_data vmd_data_month#####################
parser.add_argument('--root_path', type=str, default='../_Dataset', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='rawdata.csv', help='data file')#########################
parser.add_argument('--features', type=str, default='M',
                    help='forecasting task, options:[M, S, MS]; '
                         'M:multivariate predict multivariate, S: univariate predict univariate, '
                         'MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
parser.add_argument('--loader', type=str, default='modal', help='dataset type')
parser.add_argument('--freq', type=str, default='W',
                    help='freq for time features encoding, '
                         'options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, W:weekly, m:monthly], '
                         'you can also use more detailed freq like 15min or 3h')#########################
parser.add_argument('--checkpoints', type=str, default='checkpoints/', help='location of model checkpoints')

# forecasting task
parser.add_argument('--seq_len', type=int, default=12, help='input sequence length')#############################
parser.add_argument('--label_len', type=int, default=1, help='start token length')##############################
parser.add_argument('--pred_len', type=int, default=1, help='prediction sequence length')##############################
parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')

# model define
parser.add_argument('--enc_in', type=int, default=0, help='encoder input size; 0 means infer from data')
parser.add_argument('--dec_in', type=int, default=0, help='decoder input size; 0 means infer from data')
parser.add_argument('--c_out', type=int, default=0, help='output size; 0 means infer from data')
parser.add_argument('--d_model', type=int, default=16, help='dimension of model') ##
parser.add_argument('--n_heads', type=int, default=4, help='num of heads') ##
parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers') ##
parser.add_argument('--d_layers', type=int, default=2, help='num of decoder layers') ##
parser.add_argument('--d_ff', type=int, default=32, help='dimension of fcn') ##
parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
parser.add_argument('--factor', type=int, default=1, help='attn factor')
parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
parser.add_argument('--embed', type=str, default='timeF',
                    help='time features encoding, options:[timeF, fixed, learned]')
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')
parser.add_argument('--patch_len', type=int, default=2, help='patch length')############################
parser.add_argument('--stride', type=int, default=2, help='stride')
parser.add_argument('--prompt_domain', type=int, default=1, help='')
parser.add_argument('--llm_model', type=str, default='Deepseek_S', help='LLM model') # LLAMA, GPT2, BERT, Qwen, Deepseek, LLAMA_F
parser.add_argument('--llm_dim', type=int, default='1536', help='LLM model dimension')# LLama7b:4096; GPT2-small:768; BERT-base:768; 1b:2048; 1.5b:1536; Deepseek7b:3584


# optimization
parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
parser.add_argument('--align_epochs', type=int, default=10, help='alignment epochs')
parser.add_argument('--batch_size', type=int, default=1, help='batch size of train input data')##########################
parser.add_argument('--eval_batch_size', type=int, default=1, help='batch size of model evaluation')
parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
parser.add_argument('--des', type=str, default='test', help='exp description')
parser.add_argument('--loss', type=str, default='MSE', help='loss function')
parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
parser.add_argument('--pct_start', type=float, default=0.2, help='pct_start')
parser.add_argument('--use_amp', type=bool, help='use automatic mixed precision training', default=False)
parser.add_argument('--llm_layers', type=int, default=6)
parser.add_argument('--percent', type=int, default=100)

parser.add_argument('--baseline_path', type=str, default='',
                    help='Excel/CSV with baseline forecasts; leave empty to disable')
parser.add_argument('--product_term', type=str, default=DOMAIN.product_term,
                    help='label used for products/items in output charts')
parser.add_argument('--target_name', type=str, default=DOMAIN.target_name,
                    help='label used for the forecast target in output charts')
# ---------- 预测未来一步开关 ----------
parser.add_argument(
    '--predict_next_step',      # 布尔开关，默认关闭
    action='store_true',
    default=True,
    help='若开启，则在模型训练完毕后，\
          额外预测整个数据集结束后再向前一步的销量'
)
# ----------- 突变预测控制参数 -------------
parser.add_argument('--enable_spike', default=False,
                    help='启用突变节点判别分支')
parser.add_argument('--lambda_cls', type=float, default=100000,
                    help='权衡突变 BCE 的系数')
parser.add_argument('--spike_thresh', type=float, default=2.0)
parser.add_argument('--spike_k', type=int, default=3)
args = parser.parse_args()


def _data_file_path(root_path: str, data_path: str) -> str:
    return os.path.join(root_path, data_path)


def _data_columns(root_path: str, data_path: str) -> list[str]:
    df_head = pd.read_csv(_data_file_path(root_path, data_path), nrows=0)
    if "date" in df_head.columns:
        return [c for c in df_head.columns if c != "date"]
    return list(df_head.columns[1:])


def _infer_model_dimensions(parsed_args):
    value_cols = _data_columns(parsed_args.root_path, parsed_args.data_path)
    if not value_cols:
        raise ValueError("The input CSV must contain a date column and at least one value column.")

    if parsed_args.features == "S":
        if parsed_args.target not in value_cols:
            raise ValueError(f"target '{parsed_args.target}' was not found in {parsed_args.data_path}")
        output_cols = [parsed_args.target]
        inferred = 1
    else:
        output_cols = value_cols
        inferred = len(value_cols)
    if parsed_args.enc_in <= 0:
        parsed_args.enc_in = inferred
    if parsed_args.dec_in <= 0:
        parsed_args.dec_in = inferred
    if parsed_args.c_out <= 0:
        parsed_args.c_out = inferred
    return output_cols


product_names = _infer_model_dimensions(args)
print("model_name: ", args.llm_model)
print(f"inferred series count: {len(product_names)} | enc_in={args.enc_in}, dec_in={args.dec_in}, c_out={args.c_out}")
ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
baseline_df = load_baseline(args.baseline_path, datetime_col='Unnamed: 0') \
              if args.baseline_path else None
for ii in range(args.itr):
    args.content = load_content(args)
    setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_{}_{}'.format(
        args.task_name, args.model_id, args.model, args.data, args.features,
        args.seq_len, args.label_len, args.pred_len, args.d_model, args.n_heads,
        args.e_layers, args.d_layers, args.d_ff, args.factor, args.embed, args.des, ii)

    train_data, train_loader = data_provider(args, 'train', baseline_df=baseline_df)
    vali_data, vali_loader = data_provider(args, 'val', baseline_df=baseline_df)
    test_data, test_loader = data_provider(args, 'test', baseline_df=baseline_df)

    if args.model == 'Autoformer':
        model = Autoformer.Model(args).float()
    elif args.model == 'DLinear':
        model = DLinear.Model(args).float()
    else:
        model = TimeLLM.Model(args, baseline_df=baseline_df).float()

    path = os.path.join(args.checkpoints, setting + '-' + args.model_comment)
    if not os.path.exists(path) and accelerator.is_local_main_process:
        os.makedirs(path)

    time_now = time.time()
    train_steps = len(train_loader)
    early_stopping = EarlyStopping(accelerator=accelerator, patience=args.patience)

    trained_parameters = [p for p in model.parameters() if p.requires_grad]
    model_optim = optim.Adam(trained_parameters, lr=args.learning_rate)

    if args.lradj == 'COS':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=20, eta_min=1e-8)
    else:
        scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim, steps_per_epoch=train_steps,
                                            pct_start=args.pct_start, epochs=args.train_epochs,
                                            max_lr=args.learning_rate)
    """best_val = float("inf")
    best_path = os.path.join(path, "best.ckpt")""" # 保存最优模型的路径
    criterion = nn.MSELoss()
    mae_metric = nn.L1Loss()

    train_loader, vali_loader, test_loader, model, model_optim, scheduler = accelerator.prepare(
        train_loader, vali_loader, test_loader, model, model_optim, scheduler)

    if args.use_amp:
        scaler = torch.amp.GradScaler("cuda")

    all_train_loss = []
    all_vali_loss = []
    all_test_mae = []
    all_test_rmse = []

    if __name__ == '__main__':
        for epoch in range(args.train_epochs):
            iter_count = 0
            train_loss = []
            model.train()
            epoch_time = time.time()

            for i, data in tqdm(enumerate(train_loader), total=len(train_loader)):
                if baseline_df is None:  # 未启用 baseline
                    batch_x, batch_y, batch_x_mark, batch_y_mark = data
                    global_row_idx = col_id = None
                else:  # 启用 baseline
                    (batch_x, batch_y, batch_x_mark, batch_y_mark,
                     global_row_idx, col_id) = data

                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.to(accelerator.device)
                batch_y = batch_y.to(accelerator.device)
                batch_x_mark = batch_x_mark.to(accelerator.device)
                batch_y_mark = batch_y_mark.to(accelerator.device)

                dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float().to(accelerator.device)
                dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(accelerator.device)

                if args.use_amp:
                    with torch.amp.autocast("cuda"):
                        out = model(batch_x, batch_x_mark, dec_inp, batch_y_mark, global_row_idx, col_id)
                        if args.enable_spike and isinstance(out, tuple):
                            pred, spike_prob = out  # pred[B,T,C]  spike_prob[B,1,C]
                        else:  # 关闭或模型未返回 spike
                            pred = out if not isinstance(out, tuple) else out[0]
                            spike_prob = None
                        if args.output_attention:
                            outputs = outputs[0]
                        f_dim = -1 if args.features == 'MS' else 0
                        pred = pred[:, -args.pred_len:, f_dim:]
                        target = batch_y[:, -args.pred_len:, f_dim:]

                        loss_reg = criterion(pred, target)
                        loss_cls = 0.0
                        if args.enable_spike and spike_prob is not None:
                            spike_gt = make_spike_label(batch_x[:, :, f_dim:], target,
                                                        r=args.spike_thresh, k=args.spike_k)
                            loss_cls = spike_bce(spike_prob, spike_gt)
                        loss = loss_reg + args.lambda_cls * loss_cls  # λ 在关闭时也在，但系数只作用于 0
                        train_loss.append(loss.item())
                else:
                    out = model(batch_x, batch_x_mark, dec_inp, batch_y_mark, global_row_idx, col_id)
                    if args.enable_spike and isinstance(out, tuple):
                        pred, spike_prob = out  # pred[B,T,C]  spike_prob[B,1,C]
                    else:  # 关闭或模型未返回 spike
                        pred = out if not isinstance(out, tuple) else out[0]
                        spike_prob = None
                    if args.output_attention:
                        outputs = outputs[0]
                    f_dim = -1 if args.features == 'MS' else 0
                    pred = pred[:, -args.pred_len:, f_dim:]
                    target = batch_y[:, -args.pred_len:, f_dim:]

                    loss_reg = criterion(pred, target)
                    loss_cls = 0.0
                    if args.enable_spike and spike_prob is not None:
                        spike_gt = make_spike_label(batch_x[:, :, f_dim:], target,
                                                    r=args.spike_thresh, k=args.spike_k)
                        loss_cls = spike_bce(spike_prob, spike_gt)
                    loss = loss_reg + args.lambda_cls * loss_cls
                    train_loss.append(loss.item())

                if args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    accelerator.backward(loss)
                    model_optim.step()

                if args.lradj == 'TST':
                    adjust_learning_rate(accelerator, model_optim, scheduler, epoch + 1, args, printout=False)
                    scheduler.step()

            train_loss = np.average(train_loss)
            vali_jrmse, vali_jmae, vali_prmse, vali_pmae = vali(
                args, accelerator, model, vali_data, vali_loader, criterion, mae_metric)

            test_jrmse, test_jmae, test_prmse, test_pmae = test(
                args, accelerator, model, test_data, test_loader, criterion, mae_metric)

            all_train_loss.append(train_loss)
            all_vali_loss.append(vali_prmse)
            all_test_mae.append(test_pmae)
            all_test_rmse.append(test_prmse)

            """if vali_loss < best_val:
                best_val = vali_loss
                if accelerator.is_local_main_process:
                    torch.save(
                        accelerator.unwrap_model(model).state_dict(),
                        best_path
                    )""" # 保存最优模型的权重
            accelerator.print(
                f"Epoch {epoch + 1} | "
                f"Val-Joint  RMSE {vali_jrmse:.4f}  MAE {vali_jmae:.4f} | "
                f"Val-Pure   RMSE {vali_prmse:.4f}  MAE {vali_pmae:.4f} | "
                f"test-Joint  RMSE {test_jrmse:.4f}  MAE {test_jmae:.4f} | "
                f"Test-Pure  RMSE {test_prmse:.4f}  MAE {test_pmae:.4f}"
            )
            if accelerator.is_local_main_process:
                log_epoch_metrics(
                    epoch_idx=epoch + 1,
                    train_loss=train_loss,
                    vali_loss=vali_prmse,
                    test_mae=test_pmae,
                    test_rmse=test_prmse,
                )
            """early_stopping(vali_loss, model, path)
            if early_stopping.early_stop:
                accelerator.print("Early stopping")
                break

            if args.lradj != 'TST':
                if args.lradj == 'COS':
                    scheduler.step()
                    accelerator.print(f"lr = {model_optim.param_groups[0]['lr']:.10f}")
                else:
                    if epoch == 0:
                        args.learning_rate = model_optim.param_groups[0]['lr']
                        accelerator.print(f"lr = {model_optim.param_groups[0]['lr']:.10f}")
                    adjust_learning_rate(accelerator, model_optim, scheduler, epoch + 1, args, printout=True)
            else:
                accelerator.print(f'Updating learning rate to {scheduler.get_last_lr()[0]}')

accelerator.wait_for_everyone()"""
# 保存最终模型
"""# ---------------------------------------------------------
#  完整推理 (仅在 --export_full_pred 开启时执行)
# ---------------------------------------------------------
if args.export_full_pred and accelerator.is_local_main_process:

    # 4-1  载入最佳权重
    if os.path.exists(best_path):
        accelerator.print(f"[INFO] Load best checkpoint: {best_path}")
        model.load_state_dict(torch.load(best_path, map_location=accelerator.device))

    model.eval()
    all_preds, all_trues = [], []
    with torch.no_grad():
        for data in tqdm(test_loader, desc="Inference"):
            if len(data) == 4:
                batch_x, batch_y, batch_x_mark, batch_y_mark = data
            else:  # baseline 模式
                (batch_x, batch_y, batch_x_mark, batch_y_mark, *_ignored) = data

            batch_x  = batch_x.to(accelerator.device)
            batch_y  = batch_y.to(accelerator.device)
            batch_x_mark = batch_x_mark.to(accelerator.device)
            batch_y_mark = batch_y_mark.to(accelerator.device)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :])
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).to(accelerator.device)

            out = model(batch_x, batch_x_mark, dec_inp, batch_y_mark, global_row_idx, col_id)
            if args.output_attention:
                out = out[0]

            f_dim = -1 if args.features == "MS" else 0
            out  = out[:, -args.pred_len:, f_dim:].detach().cpu()
            true = batch_y[:, -args.pred_len:, f_dim:].detach().cpu()

            all_preds.append(out)
            all_trues.append(true)

    preds = torch.cat(all_preds, dim=0).numpy()   # [N, pred_len, C]
    np.save(f"{args.full_pred_path}.npy", preds)

    # 生成列 MultiIndex：horizon × variable
    import pandas as pd, os
    prod_names = list(
        pd.read_csv(os.path.join(args.root_path, args.data_path), nrows=0)
        .drop(columns=["date"]).columns
    )
    horizon_cols = [f"t+{i+1}" for i in range(args.pred_len)]
    col_multi = pd.MultiIndex.from_product([horizon_cols, prod_names],
                                           names=["horizon", "variable"])
    flat = preds.reshape(preds.shape[0], -1)      # [N_sample, pred_len*C]
    df_pred = pd.DataFrame(flat, columns=col_multi)
    df_pred.to_csv(f"{args.full_pred_path}.csv", index_label="sample_id")

    accelerator.print(f"[INFO] ✔ 完整预测已保存 → {args.full_pred_path}.csv / .npy")"""

if accelerator.is_local_main_process:
    path = 'checkpoints'  # unique checkpoint saving path
    del_files(path)  # delete checkpoint files
    accelerator.print('success delete checkpoints')

if accelerator.is_local_main_process:
    save_path = 'save'
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    model.eval()
    with torch.no_grad():
        for i, data in enumerate(test_loader):
            if len(data) == 4:
                batch_x, batch_y, batch_x_mark, batch_y_mark = data
                global_row_idx = col_id = None
            else:
                (batch_x, batch_y, batch_x_mark, batch_y_mark,
                 *_ignored) = data  # baseline 索引暂不使用
                global_row_idx = col_id = None
            batch_x = batch_x.to(accelerator.device)
            batch_y = batch_y.to(accelerator.device)
            batch_x_mark = batch_x_mark.to(accelerator.device)
            batch_y_mark = batch_y_mark.to(accelerator.device)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(accelerator.device)
            pred, spike_prob = model(batch_x, batch_x_mark, dec_inp, batch_y_mark, global_row_idx, col_id)
            if args.output_attention:
                pred = pred[0]

            f_dim = -1 if args.features == 'MS' else 0
            pred = pred[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:]
            spike_gt = make_spike_label(batch_x[:, :, f_dim:], batch_y,
                                        r=args.spike_thresh, k=args.spike_k)
            # 读取产品名（与 num_vars 顺序保持一致）
            prod_names = product_names

            preds = pred[0].detach().cpu().numpy()  # [pred_len, num_vars]
            trues = batch_y[0].detach().cpu().numpy()

            # 仅保存第 0 个时间步的预测 / 真实
            item_col = args.product_term or "Product"
            rows = []
            for j, name in enumerate(prod_names[:preds.shape[1]]):
                rows.append({
                    item_col: name,
                    'True': trues[0, j],
                    'Pred': preds[0, j],
                })

            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(save_path, 'forecast_result_all_vars.csv'), index=False)

            # 绘制所有变量的图像
            plt.figure(figsize=(10, 6))
            plt.rcParams['font.family'] = ['Times New Roman']
            plt.plot(df['True'], linestyle='--', label='True')
            plt.plot(df['Pred'], linestyle='-', label='Pred')
            plt.legend()
            plt.title(f'Prediction Result for All {item_col}s')
            plt.xticks(ticks=range(len(df[item_col])), labels=df[item_col].values, rotation=45)
            plt.xlabel('Time')
            plt.ylabel(args.target_name or 'Value')
            plt.tight_layout()
            plt.savefig(os.path.join(save_path, 'forecast_result_all_vars.png'))
            plt.close()
            break  # 只保存第一个 batch

    print('\n\nResults for {} runs\n\n'.format(args.itr))
    print('valid\tMAE\tRMSE')
    print('mean:\t{:.4f}\t{:.4f}'.format(np.mean(all_vali_loss), np.mean(all_test_rmse)))
    print('std:\t{:.4f}\t{:.4f}'.format(np.std(all_vali_loss), np.std(all_test_rmse)))
    print('\n\ntest|horizon\tMAE-mean\tRMSE-mean\tMAE-std\tRMSE-std')
    for i in [0]:
        print('{:d}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}'.format(
            i + 1,
            np.mean(all_test_mae), np.mean(all_test_rmse),
            np.std(all_test_mae), np.std(all_test_rmse)))

    # -------------------------------------------------------------
    # 额外功能：在完整数据尾部再向前预测 1 步
    # -------------------------------------------------------------
    if args.predict_next_step == True and accelerator.is_local_main_process:
        accelerator.print('\n[INFO] 开启 predict_next_step, 正在预测数据末尾之后 1 步……')
        save_path = 'save'
        import pandas as pd
        from pandas.tseries.frequencies import to_offset

        # 1) 读完整原始 CSV
        full_df = pd.read_csv(os.path.join(args.root_path, args.data_path))
        # 最后 seq_len 行作为编码器输入
        x_enc_arr = full_df.iloc[-args.seq_len:, 1:].to_numpy(dtype=np.float32)  # 1 列为日期，其余为数值
        x_enc = torch.tensor(x_enc_arr).unsqueeze(0).to(accelerator.device)  # [1, seq_len, enc_in]

        # 2) 构造 decoder 输入：最后 label_len 行 + pred_len 行零
        label_arr = full_df.iloc[-args.label_len:, 1:].to_numpy(dtype=np.float32)
        dec_inp = torch.cat([
            torch.tensor(label_arr).unsqueeze(0),
            torch.zeros((1, args.pred_len, args.enc_in), dtype=torch.float32)
        ], dim=1).to(accelerator.device)  # [1, label_len+pred_len, enc_in]

        # 3) 前向推理
        with torch.no_grad():
            res = model(x_enc, None, dec_inp, None)
            fut_pred = res[0] if isinstance(res, tuple) else res
            fut_out = fut_pred[:, 0, :].squeeze(0).cpu().numpy()

        # 4) 生成时间戳（基于 freq 推出下一时刻）
        last_date = pd.to_datetime(full_df['date'].iloc[-1])
        next_date = (last_date + to_offset(args.freq)).strftime('%Y-%m-%d')

        # 5) 保存为 csv ──保持不变
        fut_df = pd.DataFrame(
            data=[fut_out],
            # 列名设置为产品名（与 num_vars 顺序保持一致）
            columns=list(
                pd.read_csv(os.path.join(args.root_path, args.data_path), nrows=0)
                .drop(['date'], axis=1).columns
            )
        )
        fut_df.insert(0, 'Time', next_date)
        fut_df.to_csv(os.path.join(save_path, 'next_step_prediction.csv'), index=False)

        # 6) 绘制预测结果图
        # --------------------------------------------------------------
        pred_series = fut_df.iloc[0, 1:]  # index = 产品名，values = 预测销量

        plt.figure(figsize=(12, 6))
        plt.style.use('ggplot')
        bars = plt.bar(pred_series.index, pred_series.values)

        # 可选：柱顶显示数值标签
        for bar in bars:
            h = bar.get_height()
            plt.annotate(f'{h:.1f}',
                         xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3),
                         textcoords='offset points',
                         ha='center', va='bottom')

        plt.title(f'Next-Step Predicted {args.target_name} per {args.product_term}')
        plt.ylabel(f'Predicted {args.target_name}')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        plt.savefig(os.path.join(save_path, 'next_step_prediction.png'), dpi=150)
        plt.close()
        # --------------------------------------------------------------

        accelerator.print(f'[INFO] 下一步销量预测已保存至 {os.path.join(save_path, "next_step_prediction.csv")}')
        accelerator.print(f'[INFO] 下一步销量预测图已保存至 {os.path.join(save_path, "next_step_prediction.png")}')
        accelerator.print('[INFO] predict_next_step 完成！')
