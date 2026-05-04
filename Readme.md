
# Strategic-Forecaster: 基于 LLM 与波特五力的通用销量预测框架

**Strategic-Forecaster** 是一个将经典的**波特五力战略分析 (Porter's Five Forces)** 与深度学习时序模型深度融合的通用预测框架。该项目通过大语言模型 (LLM) 提取非结构化行业知识，并将其量化为竞争特征，旨在解决传统预测模型缺乏行业洞察和可解释性的痛点。

## 核心特性

*   **战略量化引擎**：自动对行业资料进行波特五力评分（供应商议价能力、购买者议价能力、潜在进入者威胁、替代品威胁及同业竞争），将定性信息转化为定量特征。
*   **模块化设计**：支持纯数据驱动训练模式，或按需开启 LLM 增强模块（知识库、五力分析、报告生成）。
*   **多变量支持**：支持多产品、多 SKU、多区域的并行销量预测。
*   **可解释性报告**：自动生成结合了市场竞争态势评分与数值预测结果的深度分析报告。

---

##  快速开始

### 1. 准备销量数据
框架默认读取 `_Dataset/rawdata.csv`。请确保数据格式为**宽表**，第一列为 `date`，后续每一列为一个预测目标的销量。

*   **宽表格式示例**：
    ```csv
    date,SKU_A,SKU_B,SKU_C
    2024-01-31,120,80,0
    2024-02-29,150,90,10
    ```
*   **数据转换**：如果你的原始数据是**长表**（按行排列产品），可以使用内置脚本进行转换：
    ```bash
    python tools/prepare_sales_data.py --input examples/sales_long_template.csv --output _Dataset/rawdata.csv --date-col date --item-col product --value-col sales --freq M
    ```

### 2. 配置行业属性
在 `_Config/config.yaml` 中定义你的行业领域及检索关键词：
```yaml
domain:
  industry: 服装零售
  topic: apparel retail sales demand inventory
  queries: 
    - 服装零售
    - 女装
  product_term: SKU  # 你的预测单位名称
  target_name: 销量   # 预测指标名称
```

### 3. 运行模式选择
通过修改 `_Config/config.yaml` 中的 `switches` 开关来灵活配置运行流程：

*   **模式 A：极简训练（仅数值预测）**
    ```yaml
    switches:
      knowledge_base: false
      summary_agent: false
      train: true
      report_agent: false
    ```
*   **模式 B：全流程开启（行业知识增强）**
    *需先在 `support/` 文件夹下放入相关的 `.txt` 行业资料[cite: 1]。*
    ```yaml
    switches:
      knowledge_base: true
      summary_agent: true
      train: true
      report_agent: true
    ```

### 4. 启动项目
```bash
python Orchestrator.py --config _Config/config.yaml
```

---

## 输出成果

运行完成后，系统将在 `save/` 目录下生成以下分析成果：

*   **战略洞察**：
    *   `industry_forces.json`: 波特五力量化评分数据。
    *   `industry_forces_radar.png`: 市场竞争态势雷达图。
*   **预测结果**：
    *   `next_step_prediction.csv`: 未来时段的预测数值。
    *   `next_step_prediction.png`: 预测趋势可视化曲线。
*   **分析报告**：集成行业背景与预测结论的自动分析文档。

---

## 项目结构说明
*   `_Config/`: 存放配置文件，可参考 `config.sales.yaml` 模板。
*   `_Dataset/`: 存放原始销量 CSV 数据文件。
*   `support/`: 存放用于 LLM 学习的行业知识库文档（.txt）。
*   `tools/`: 数据处理与格式转换工具脚本。
```