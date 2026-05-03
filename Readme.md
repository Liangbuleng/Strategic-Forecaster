# KECFF 通用销量预测项目

KECFF 已改造成“通用销量预测 + 可选行业知识增强”的项目结构。默认只运行预测训练阶段；行业知识库、五力分析、报告生成都可以在 `_Config/config.yaml` 中按需开启。

## 1. 用户需要准备什么

### 宽表销量数据

默认训练文件为 `_Dataset/rawdata.csv`，格式必须是：

```csv
date,SKU_A,SKU_B,SKU_C
2024-01-31,120,80,0
2024-02-29,150,90,10
```

第一列必须是 `date`，后面的每一列都是一个要预测的产品、SKU、品类、渠道或区域销量序列。

参考模板：

```text
examples/sales_template.csv
```

### 长表销量数据

如果用户原始数据是：

```csv
date,product,sales
2024-01-31,SKU_A,120
2024-01-31,SKU_B,80
```

可以先转成宽表：

```bash
python tools/prepare_sales_data.py --input examples/sales_long_template.csv --output _Dataset/rawdata.csv --date-col date --item-col product --value-col sales --freq M
```

### 行业配置

用户主要改 `_Config/config.yaml` 的 `domain`：

```yaml
domain:
  industry: 服装零售
  topic: apparel retail sales demand inventory
  queries:
    - 服装零售
    - 女装
    - 电商渠道
  support_dir: support
  forces_file: save/industry_forces.json
  product_term: SKU
  target_name: 销量
```

### 行业资料

如果开启知识模块，把用户自己的行业资料放到：

```text
support/
```

支持 `.txt` 文件。文件名不再要求包含固定行业名。

## 2. 默认最小运行方式

默认配置只开启训练：

```yaml
switches:
  base_model: false
  knowledge_base: false
  summary_agent: false
  train: true
  report_agent: false
```

运行：

```bash
python Orchestrator.py --config _Config/config.yaml
```

训练脚本会自动读取 `_Dataset/rawdata.csv`，并根据除 `date` 外的列数自动设置 `enc_in / dec_in / c_out`。

## 3. 开启行业知识增强

当 `support/` 中已有行业资料后，可逐步开启：

```yaml
switches:
  knowledge_base: true
  summary_agent: true
  train: true
  report_agent: true
```

五力分析输出默认写到：

```text
CFF/save/industry_forces.json
CFF/save/industry_forces_radar.png
```

预测输出默认写到：

```text
CFF/save/next_step_prediction.csv
CFF/save/next_step_prediction.png
```

## 4. 配置模板

可参考：

```text
_Config/config.sales.yaml
```

