# FUEL-X v1.2.0 —— 燃料元件几何-热力风险快速筛查工具

## 一、这是什么

FUEL-X（Fuel Element Unified eXplorer）是一个面向快堆燃料元件的**筛查级**（screening-level）分析工具，
用于快速评估燃料芯块偏心、非圆（椭圆）形状、smeared density、间隙/键合方式对以下指标的影响：

- 周向最小/最大间隙与 open-gap / near-contact / initial-contact 状态判据
- 周向温度分布与中心温度估算
- 约束热应力 proxy 与形状对比、安全偏心边界
- 温度依赖物性（U-Zr 热导/弹模）后处理诊断
- swelling 驱动的 gap closure 燃耗**筛查**
- 金属燃料（U-Zr）蠕变应变率**诊断**
- 参数扫描、多工况对比、HTML 报告、case JSON 导入导出

界面基于 Streamlit，所有结果在浏览器中交互查看。

> **定位说明**：FUEL-X 是快速筛查与参数趋势分析工具，采用解析/半解析模型，
> **不替代** BISON/MOOSE 等三维有限元燃料性能程序。温度依赖物性、swelling、蠕变等
> 增强模块为后处理诊断/筛查，未与主计算全耦合，具体数值不应当作高保真预测使用。

## 二、运行方法

需要 Python 3.10 及以上。在本文件夹（含 `app.py` 的目录）下打开终端：

```bash
# 1)（建议）建立虚拟环境
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 2) 安装依赖
pip install -r requirements.txt

# 3) 启动
streamlit run app.py
```

启动后浏览器会自动打开 http://localhost:8501 。
若未自动打开，手动在浏览器访问终端里给出的 Local URL 即可。

## 三、建议验收工况

| 工况 | 形状 | a/b | 偏心 / mm | 预期状态 |
|---|---|---|---|---|
| 1 | circular | 1.00 | 0.50 | open gap |
| 2 | elliptical | 1.20 | 0.30 | near-contact |
| 3 | elliptical | 1.20 | 0.50 | initial contact / invalid |

三种工况下各 Tab（Overview / Main result / Shape comparison / Safe boundary /
Parametric scan / Burnup / Data 等）均应正常显示。

`cases/` 目录内置了若干预设工况，可在左侧 “Case preset 工况管理” 中导入，
也可在 Data 页导出当前工况为 JSON、之后再导入复现。

## 四、目录结构

```
FUEL-X_v1.2/
├── app.py                  # Streamlit 主程序（界面与交互）
├── requirements.txt        # 运行依赖
├── cases/                  # 内置预设工况 (JSON)
└── fuel_x_core/            # 计算内核（与界面分离）
    ├── config.py           # 软件元信息与版本
    ├── materials.py        # 材料库
    ├── geometry.py         # 几何/间隙计算
    ├── thermal.py          # 温度计算
    ├── mechanics.py        # 热膨胀/约束热应力
    ├── conductance.py      # 间隙导热模型
    ├── analysis.py         # 周向剖面/形状对比/边界/敏感性
    ├── risk.py             # 风险判据与汇总
    ├── cases.py            # 工况读写与校验
    ├── state.py            # 数据结构
    └── verification.py     # 基础自检
```

## 五、物性与模型依据

- U-Zr 热导率、弹性模量、蠕变、swelling：Matthews et al. (2023)，并以 EBR-II X441 为参照
- 偏心/椭圆几何效应与失效判据讨论：Paaren et al. (2021)
- 金属燃料行为与 smeared density 设计依据：Hofman et al. (1997)、Crawford et al. (2007)
- HT9 包壳热导率温度依赖：Matthews (2023) Table 3；热蠕变：Ryu et al. (2010)
- 间隙导热框架：Toptan et al.

界面中所有简化假设与适用范围均有就地标注。

----------------------------------------------------------------
版本：v1.2.0 ｜ 日期：2026-08-27
