import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import subprocess
import warnings
import pickle

warnings.filterwarnings("ignore")
subprocess.run(["python", "DataPreprocessing.py"])
with open('save/num_kinds.txt', 'r') as f:
    num_kinds = int(f.read())
with open('save/vmd_list.pkl', 'rb') as f:
    vmd_list = pickle.load(f)
num_nodes = sum(vmd_list[:num_kinds])
num_nodes_attention = sum(vmd_list[num_kinds:])
subprocess.run(["python", "generate_training_data.py"])
subprocess.run(["python", "multi_step.py", '--num_nodes', str(num_nodes), '--num_nodes_attention', str(num_nodes_attention)])
df1 = pd.read_excel(r"save\pred.xlsx")
df2 = pd.read_excel(r"save\label.xlsx")
df3 = pd.read_excel(r"save\real.xlsx")
df4 = pd.read_excel(r"save\residual.xlsx")
vmd_list = vmd_list[:num_kinds]
df11 = []
df22 = []
df33 = []
df44 = []
df55 = []
ist = 1
for i in range(num_kinds):
    ied = ist + vmd_list[i]
    df11.append(sum(df1.iloc[-1, ist:ied]))
    df22.append(sum(df2.iloc[-1, ist:ied]))
    df33.append(df3.iloc[-1, 1 + i])
    df44.append(df4.iloc[-1, i])
    df55.append(sum(df4.iloc[-10:-1, i]) / 10)
    ist = ied
print("pred", df11)
print("label:", df22)
print("real:", df33)
print(df44)
print(df55)
for i in range(num_kinds):
    df11[i] = df55[i] + df11[i]
    df11[i] = np.exp(df11[i]) - 1
    df22[i] = df44[i] + df22[i]
    df22[i] = np.exp(df22[i]) - 1
print(df11)
# save df11
df11 = pd.DataFrame(df11)
df11.T.to_excel(r"result\prediction_result.xlsx")
subprocess.run(["python", "inference.py"])
"""plt.plot(df11, label='pred')
plt.plot(df22, label='label')
plt.plot(df33, label='real')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.xlabel('型号')
plt.ylabel('销量')
labels = ['PLE140', 'PLE070', 'PLEK140', 'PLEK090', 'PLEK070', 'PLE110', 'PLE090',
          'PLE170', 'PLEK170', 'PLEK110', 'PLE085', 'PLES090', 'PLEK210', 'PLES140',
          'PLE210', 'PLES110', 'PLES170', 'PLESK110', 'PLEKS170', 'PLESK090', 'PLEKS140',
          'PLESK140', 'PLEAXF135', 'PLEAF140', 'PLE075', 'PLEK330', 'PLES070', 'PLEKS110']
labels.reverse()
plt.xticks(np.arange(1, 29, 1), labels, fontsize=6)
plt.title('pred_ture')
plt.legend()
plt.grid()
plt.show()"""
