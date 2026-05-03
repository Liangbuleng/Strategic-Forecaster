from typing import Optional

import pandas as pd

def load_baseline(path:str, datetime_col: Optional[str] = None):
    """
    Parameters
    ----------
    path : str
        .xlsx 路径（行=时间步，列=产品）
    datetime_col : str | None
        若 Excel 有单独的日期列，填列名；否则默认索引已是日期
    """
    df = pd.read_excel(path, index_col=datetime_col)
    df.index = pd.to_datetime(df.index)          # 与你 Dataset 的日期格式保持一致
    return df