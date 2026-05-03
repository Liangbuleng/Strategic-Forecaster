import argparse
import pandas as pd
import numpy as np
from vmdpy import VMD
from scipy.stats import shapiro
from scipy.stats import wasserstein_distance
import json
import pickle
import warnings
import os

warnings.filterwarnings("ignore")


def main(args):
    print('开始进行数据预处理')
    all_sheets = pd.read_excel(args.file_path, sheet_name=None)
    df = pd.concat(all_sheets.values(), ignore_index=True)
    df_divided_type = {}
    df_divided_type_diqu = {}
    diqus = df['地区'].unique()
    df['type'] = df['物料名称'].apply(lambda x: x.split('-')[0]) #得到产品级时间序列
    types = df['type'].unique()
    num_kinds = len(types)
    print(f"共有{num_kinds}种物料需要预测")
    with open(r'save/num_kinds.txt', 'w') as f:
        f.write(str(num_kinds))
    for type in types:
        dfmonment = df[df['type'] == type].groupby('日期')['实发数量'].sum()
        dfmonment.index = pd.to_datetime(dfmonment.index)
        all_dates = pd.date_range(start='2021-01-01', end='2023-12-30')
        dfmonment = dfmonment.reindex(all_dates, fill_value=0)
        df_divided_type[type] = dfmonment #存储按类型聚合的数据
    num_nodes_attention = 0

    nodes_reflect = {}  # 记载注意力机制节点间的映射
    key, value = 0, 0
    for type in types:
        nodes_reflect[key] = []
        for diqu in diqus:
            if (df[(df['type'] == type) & (df['地区'] == diqu)]).empty:
                continue
            else:
                nodes_reflect[key].append(value)
                value += 1
                num_nodes_attention += 1
                dfmonment = df[(df['type'] == type) & (df['地区'] == diqu)].groupby('日期')['实发数量'].sum()
                dfmonment.index = pd.to_datetime(dfmonment.index)
                all_dates = pd.date_range(start='2021-01-01', end='2023-12-30')
                dfmonment = dfmonment.reindex(all_dates, fill_value=0)
                df_divided_type_diqu[type + ',' + diqu] = dfmonment
        key += 1
    nodes_reflect_dict = {3 * k + i: [3 * x for x in v] for k, v in nodes_reflect.items() for i in range(3)}

    # df_diqu=pd.concat(df_divided_diqu,axis=1)
    df_type = pd.concat(df_divided_type, axis=1)
    np.save(r'loss_weight.npy', df_type.sum().values)
    df_type_diqu = pd.concat(df_divided_type_diqu, axis=1)

    if args.pred_part == 'diqu':
        '''
        if args.method=='month':
            df_divided=pd.concat([df_diq],axis=1).resample('M').sum()
        elif args.method=='week':
            df_divided=pd.concat([df_diq],axis=1).resample('W').sum()
        print(f'num_nodes for predicting diqu is{4*num_nodes_diqu}')
        print(f'num_nodes for attention is {4*num_nodes_type}')
    '''

    elif args.pred_part == 'type':
        if args.method == 'month':
            df_divided = pd.concat([df_type, df_type_diqu], axis=1).resample('M').sum()
        elif args.method == 'week':
            df_divided = pd.concat([df_type, df_type_diqu], axis=1).resample('W').sum()
        # print(f'num_nodes for predicting type is{4*num_nodes_type}')
        # print(f'num_nodes for attention is {4*num_nodes_type_diqu}')
    # print("="*200)
    df_divided = df_divided.applymap(lambda x: np.log(x + 1))
    df_type_ = df_type.resample('M').sum()
    df_type_.to_excel(r"save\real.xlsx")
    # 第一列命名为date
    df_type_.reset_index(inplace=True)
    df_type_.rename(columns={'index': 'date'}, inplace=True)
    df_type_.to_csv(r"..\_Dataset\rawdata.csv", index=False)
    vmd_results = pd.DataFrame()
    Residual = pd.DataFrame()
    vmd_dict = {}
    for column in df_divided.columns:
        # if args.method=='month':
        # vmd_results[f'ori{column}']=df_divided[column]
        # elif args.method=='week':
        # vmd_results[f'ori{column}']=df_divided[column][:-1]
        signal = df_divided[column].values
        # VMD的参数设置
        alpha = 2000  # 数据保真度约束的平衡参数
        tau = 0  # 噪声容忍度（无严格的保真执行）
        K = range(3, 30)  # 要恢复的模态数
        DC = 0  # 不施加直流分量
        init = 1  # 初始化omegas为均匀分布
        tol = 1e-7  # 收敛准则的容忍度
        # 运行VMD
        for k in K:
            u, u_hat, omega = VMD(signal, alpha, tau, k, DC, init, tol)
            u_sum = np.sum(u, axis=0)
            # print((u_sum))
            # print(len(u_sum))
            residual = signal - u_sum
            # print(residual)
            statistic, p_value = shapiro(residual)
            if p_value > 0.05:
                for i in range(k):  # 将分解的模态存储到新的DataFrame中
                    vmd_results[f'{column}_IMF{i + 1}'] = u[i, :]
                vmd_dict[column] = k
                Residual[f'{column}'] = residual
                break
            else:
                vmd_dict[column] = k
        if vmd_dict[column] == max(K):
            print('residual no normal')

    Residual.to_excel(r"save\residual.xlsx", index=False)
    # print(vmd_results)
    # 求num_nodes
    vmd_list = list(vmd_dict.values())
    with open(r'save/vmd_list.pkl', 'wb') as f:
        pickle.dump(vmd_list, f)
    num_nodes = sum(vmd_list[:num_kinds])
    num_nodes_attention = sum(vmd_list[num_kinds:])

    # 相关矩阵构图
    corr_type_ids = list(vmd_results.iloc[:, :num_nodes].columns)
    corr_type_id_to_ind = {corr_type_ids[i]: i for i in range(len(corr_type_ids))}
    if args.corr_method == 'spearman':
        corr_type = vmd_results.iloc[:, :num_nodes].corr(method='spearman')
        corr_type = (corr_type > 0.7).astype(int).to_numpy()
    elif args.corr_method == 'pearson':
        corr_type = vmd_results.iloc[:, :num_nodes].corr(method='pearson')
        corr_type = (corr_type > 0.7).astype(int).to_numpy()
    elif args.corr_method == 'wasserstein':
        corr_type = np.zeros((num_nodes, num_nodes))
        for i in range(num_nodes):
            for j in range(num_nodes):
                corr_type[i, j] = wasserstein_distance(vmd_results.iloc[:, i], vmd_results.iloc[:, j])
        corr_type = (corr_type > 0.7).astype(int)
    corr_type_diqu_ids = list(vmd_results.iloc[:, num_nodes:].columns)
    corr_type_diqu_id_to_ind = {corr_type_diqu_ids[i]: i for i in range(len(corr_type_diqu_ids))}
    if args.corr_method == 'spearman':
        corr_type_diqu = vmd_results.iloc[:, num_nodes:].corr(method='spearman')
        corr_type_diqu = (corr_type_diqu > 0.7).astype(int).to_numpy()
    elif args.corr_method == 'pearson':
        corr_type_diqu = vmd_results.iloc[:, num_nodes:].corr(method='pearson')
        corr_type_diqu = (corr_type_diqu > 0.7).astype(int).to_numpy()
    elif args.corr_method == 'wasserstein':
        corr_type_diqu = np.zeros((num_nodes_attention, num_nodes_attention))
        for i in range(num_nodes_attention):
            for j in range(num_nodes_attention):
                corr_type_diqu[i, j] = wasserstein_distance(vmd_results.iloc[:, num_nodes + i], vmd_results.iloc[:, num_nodes + j])
        corr_type_diqu = (corr_type_diqu > 0.7).astype(int)
    # 在保存文件之前添加目录创建代码
    os.makedirs(r'..\_Dataset\sensor_graph', exist_ok=True)
    os.makedirs(r'save', exist_ok=True)
    with open(r'..\_Dataset\sensor_graph\corr_type.pkl', 'wb') as f:
        pickle.dump((corr_type_ids, corr_type_id_to_ind, corr_type), f)
    with open(r'..\_Dataset\sensor_graph\corr_type_diqu.pkl', 'wb') as f:
        pickle.dump((corr_type_diqu_ids, corr_type_diqu_id_to_ind, corr_type_diqu), f)

    print('=' * 200)
    print(f'num_nodes for predicting type is {num_nodes}')
    print(f'num_nodes for attention is {sum(vmd_list[num_kinds:])}')
    with open(args.nodes_reflect_dict, 'w') as f:
        json.dump(nodes_reflect_dict, f)
    vmd_results.to_hdf(args.out_dir, key='df_vmd', mode='w')
    print("数据预处理已完成")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--file_path", type=str, default=r"../_Dataset/data.xlsx", help='raw data'
    )
    parser.add_argument(
        "--out_dir", type=str, default=r"../_Dataset/data_vmd.h5", help='the path to save the data which has been vmd'
    )
    parser.add_argument(
        "--pred_part", type=str, default='type', help="which to need to pred"
    )
    parser.add_argument(
        "--method", type=str, default='month', help='month or week'
    )
    parser.add_argument(
        "--nodes_reflect_dict", type=str, default=r'../_Dataset/nodes_reflect_dict.json', help='path of nodes_reflect_dict'
    )
    parser.add_argument(

        "--corr_method", type=str, default='wasserstein', help='the method of correlation'
    )
    args = parser.parse_args()
    main(args)
