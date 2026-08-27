# -*- coding: utf-8 -*-
"""
FUEL-X Enhanced — Fuel Element Unified eXplorer
增强版：温度依赖物性 / swelling 燃耗 / 包壳热工 / 参数扫描 / 多工况对比 /
       Plotly 交互图 / HTML 报告 / 风险判据透明化 / Benchmark 框架
"""

import math
import json
import datetime

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go

from fuel_x_core.config import (
    APP_NAME,
    APP_FULL_NAME,
    APP_VERSION,
    MODEL_LEVEL,
)
from fuel_x_core.materials import FUEL_LIBRARY, default_bond_conductivity
from fuel_x_core.geometry import gap_thickness as core_gap_thickness
from fuel_x_core.cases import load_case_presets, validate_case
from fuel_x_core.risk import summarize_profile as core_summarize_profile
from fuel_x_core.risk import gap_status as core_gap_status
from fuel_x_core.analysis import build_profile as core_build_profile
from fuel_x_core.analysis import build_shape_comparison_table
from fuel_x_core.analysis import build_safe_boundary_table
from fuel_x_core.analysis import build_eccentricity_sensitivity_table
from fuel_x_core.verification import run_basic_verification
from fuel_x_core.conductance import (
    CONDUCTANCE_MODEL_EQUIVALENT,
    CONDUCTANCE_MODEL_SODIUM_BOND,
    CONDUCTANCE_MODEL_GAS_GAP_SIMPLIFIED,
    default_conductance_model,
)

# ============================================================
# 增强物理模型：温度依赖物性 / swelling / 包壳
# ============================================================

# 温度依赖热导率 W/m/K，T in K
# U-Zr: Matthews et al., JNM 578 (2023) Eq.19，组分+温度依赖
# UO2: 1/k = A + B·T 简化形式（Fink/Lucuta screening）
TEMP_DEPENDENT_K = {
    "metallic U-Zr": {
        "type": "matthews_uzr",
        "zr_wt_pct": 10.0,
        "source": "Matthews et al., JNM 578 (2023) Eq.19, U-xPu-yZr",
    },
    "UO2": {
        "type": "uo2", "A": 0.07, "B": 2.2e-4,
        "source": "Fink/Lucuta UO2 thermal conductivity (screening)",
    },
}

# Swelling 肿胀模型（Matthews 2023 Eq.28 + Hofman 1997）
# solid: 1.5 %/at.%（固体裂变产物）；total: 3 %/at.%（固体+气体工程经验值）
# 饱和 ~30 vol%：气泡互连释气阈值（Hofman）
SWELLING_MODELS = {
    "metallic U-Zr": {
        "solid_rate_pct_per_atpct": 1.5,
        "total_rate_pct_per_atpct": 3.0,
        "saturation_pct": 30.0,
        # 注：30% 是 Hofman 1997 总肿胀(ΔV/V)工程饱和值；
        # Matthews 2023 的孔隙【孔隙率】连通阈值为 f_start=0.23/f_end=0.25，二者口径不同
        "pore_interconnect_start": 0.23,
        "pore_interconnect_end": 0.25,
        "source": "Solid: Matthews Eq.28 (1.5%/at.%); Total eng: Hofman 1997 ~30% ΔV/V; pore interconnect f=0.23-0.25 (Matthews)",
    },
}

# 包壳材料库（筛查级）
CLADDING_LIBRARY = {
    "HT9": {"k": 22.0, "thickness_mm": 0.50, "source": "HT9 ferritic-martensitic steel, typical SFR cladding"},
    "15-15Ti": {"k": 18.0, "thickness_mm": 0.45, "source": "15-15Ti austenitic stainless steel, BN-type"},
    "custom": {"k": 20.0, "thickness_mm": 0.50, "source": "user-defined"},
}


def cladding_k_temp(name, T_K, k_user=None):
    """包壳热导率 W/m/K。HT9 用 Matthews 2023 Table 3 温度多项式；
    λ=29.7-6.67e-2T+2.18e-4T²-2.53e-7T³+9.62e-11T⁴；其余用用户/常数。"""
    if name == "HT9":
        k = (29.7 - 6.67e-2 * T_K + 2.18e-4 * T_K ** 2
             - 2.53e-7 * T_K ** 3 + 9.62e-11 * T_K ** 4)
        return max(5.0, k)
    return float(k_user) if k_user is not None else CLADDING_LIBRARY.get(name, {}).get("k", 20.0)


def temp_dependent_k(material, T_K, k_ref_user=None, zr_wt_pct=10.0):
    """返回温度 T 下的燃料热导率 W/m/K。
    U-Zr 用 Matthews 2023 Eq.19 完整组分模型；UO2 用 1/k=A+BT。"""
    model = TEMP_DEPENDENT_K.get(material)
    if model is None:
        return k_ref_user if k_ref_user is not None else 15.0
    if model["type"] == "matthews_uzr":
        w_zr = zr_wt_pct / 100.0
        # Eq.19a-c 纯组分
        lam_u = 21.7 + 1.59e-2 * T_K + 5.91e-6 * T_K ** 2
        lam_zr = 8.85 + 7.08e-3 * T_K + 2.53e-6 * T_K ** 2 + 2.99e3 / T_K
        # Eq.19d U-Zr 混合修正
        delta_uzr = (-97.0 + 178 * w_zr - 95.9 * w_zr ** 2
                     + 8.35e-3 * T_K + 2.93e-5 * T_K ** 2
                     - 5.69e-3 * w_zr * T_K)
        # Eq.19f（无 Pu）
        sqrt_term = math.sqrt(max(1.0 - w_zr, 0.0))
        k = ((1 - sqrt_term) * lam_zr
             + sqrt_term * ((1 - w_zr) * lam_u + w_zr * delta_uzr))
        return max(3.0, k)
    if model["type"] == "uo2":
        inv_k = model["A"] + model["B"] * T_K
        return max(1.0, 1.0 / inv_k)
    return k_ref_user if k_ref_user is not None else 15.0


def temp_dependent_E_uzr(T_K, zr_wt_pct=10.0):
    """U-Zr 弹性模量 GPa，Matthews 2023 Eq.24b（无 Pu）。
    E_UZr = 219 - 0.0631T - 5.06e-5 T² - 164X_Zr + 65.8X_Zr² + 0.0939 T X_Zr
    注意：Eq.24 的 X_Zr 是【原子分数】，而热导率 Eq.19 用重量分数，需换算。"""
    w = zr_wt_pct / 100.0  # weight fraction
    # weight -> atom fraction（M_Zr=91.224, M_U=238.03）
    x = (w / 91.224) / (w / 91.224 + (1 - w) / 238.03)
    e = (219 - 0.0631 * T_K - 5.06e-5 * T_K ** 2
         - 164 * x + 65.8 * x ** 2 + 0.0939 * T_K * x)
    return max(10.0, e)


# ---- 蠕变模型（Matthews 2023 Eq.27a-d）----
# U-xPu-yZr 相转变温度（Matthews Table 6, X441 BISON 取值）
T_ALPHA_DELTA = 877.0   # K, alpha/delta -> beta/gamma
T_GAMMA = 936.0         # K, -> gamma
# 单次裂变能（Matthews Eq.4: kappa = 3.412e-11 J/fission）
FISSION_ENERGY = 3.412e-11  # J/fission


def fission_rate_density(q_surface_W_m2, radius_m):
    """由表面热流估算体积裂变率密度 fissions/m³/s。圆柱 q'''≈2q''/R。"""
    if radius_m <= 0:
        return 0.0
    q_vol = 2.0 * q_surface_W_m2 / radius_m
    return q_vol / FISSION_ENERGY


def creep_strain_rate(T_K, sigma_MPa, porosity=0.0, fission_rate=0.0):
    """U-xPu-yZr 蠕变应变率 [1/s]，Matthews Eq.27a-d。
    σ: von Mises 应力 MPa；f: 孔隙率；Ḟ: 裂变率密度 fissions/m³/s。
    返回 (总应变率, 各分量dict, 相区)。"""
    f = max(0.0, min(porosity, 0.5))
    sig_eff = sigma_MPa / max((1.0 - f) ** (2.0 / 3.0), 1e-6)

    # Eq.27a 辐照蠕变
    eps_irr = 7.7e-29 * fission_rate * sigma_MPa

    # 热蠕变激活项
    exp_alpha = math.exp(-5.2e4 / (1.987 * max(T_K, 1.0)))
    exp_gamma = math.exp(-2.85e4 / (1.987 * max(T_K, 1.0)))

    # Eq.27b α扩散蠕变
    eps_alpha_diff = 5e4 * (1 + 7.9 * f + 470 * f ** 2) * exp_alpha * sigma_MPa
    # Eq.27c α位错蠕变
    eps_alpha_dis = 6.0 * exp_alpha * sig_eff ** 4.5
    # Eq.27d γ蠕变
    eps_gamma = 0.08 * exp_gamma * sig_eff ** 3.0

    if T_K < T_ALPHA_DELTA:
        total = eps_irr + eps_alpha_diff + eps_alpha_dis
        phase = "alpha+delta"
    elif T_K > T_GAMMA:
        total = eps_irr + eps_gamma
        phase = "gamma"
    else:
        # β+γ 区线性插值
        w = (T_K - T_ALPHA_DELTA) / max(T_GAMMA - T_ALPHA_DELTA, 1e-6)
        alpha_total = eps_irr + eps_alpha_diff + eps_alpha_dis
        gamma_total = eps_irr + eps_gamma
        total = (1 - w) * alpha_total + w * gamma_total
        phase = "beta+gamma"

    return total, {
        "irr": eps_irr, "alpha_diff": eps_alpha_diff,
        "alpha_dis": eps_alpha_dis, "gamma": eps_gamma,
    }, phase


def swelling_volume_fraction(material, burnup_atpct, mode="total"):
    """返回给定燃耗(at.%)下的体积肿胀分数 ΔV/V0。
    mode='solid': 固体裂变产物 1.5%/at.%（Matthews Eq.28）
    mode='total': 总肿胀 3%/at.% 工程经验值（固体+气体），~30% 互连饱和"""
    model = SWELLING_MODELS.get(material)
    if model is None:
        return 0.0
    rate_key = "solid_rate_pct_per_atpct" if mode == "solid" else "total_rate_pct_per_atpct"
    raw = model[rate_key] * burnup_atpct / 100.0
    sat = model["saturation_pct"] / 100.0
    return min(raw, sat)


def swollen_radius(radius_0, dv_v0):
    """各向同性肿胀：V/V0 = (r/r0)^3 -> r = r0*(1+ΔV/V0)^(1/3)"""
    return radius_0 * (1.0 + dv_v0) ** (1.0 / 3.0)


def cladding_outer_temp(t_clad_inner_K, q_flux, r_inner_m, thickness_m, k_clad):
    """圆柱包壳稳态导热：T_outer = T_inner - q''*r_i/k * ln(r_o/r_i)"""
    r_outer = r_inner_m + thickness_m
    if r_outer <= r_inner_m or k_clad <= 0:
        return t_clad_inner_K
    return t_clad_inner_K - q_flux * r_inner_m / k_clad * math.log(r_outer / r_inner_m)


def estimate_gap_closure_burnup(material, r_fuel_mm, min_gap_mm, axis_ratio=1.0):
    """估算 min gap 因肿胀闭合时的燃耗 at.%（简化：径向肿胀吃掉 gap）。"""
    model = SWELLING_MODELS.get(material)
    if model is None or min_gap_mm <= 0:
        return float("nan")
    # 长轴方向（gap 最小方向）肿胀
    a_0 = r_fuel_mm * math.sqrt(axis_ratio)
    # 需要的径向膨胀量 = min_gap
    needed_dv = ((a_0 + min_gap_mm) / a_0) ** 3 - 1.0
    rate = model["total_rate_pct_per_atpct"] / 100.0
    burnup = needed_dv / rate
    sat_burnup = (model["saturation_pct"] / 100.0) / rate
    return min(burnup, sat_burnup)


# ============================================================
# Plotly 辅助函数（plotly 为必需依赖）
# ============================================================

# plotly 是增强版必需依赖，HAS_PLOTLY 恒 True；保留常量以简化条件分支
HAS_PLOTLY = True


def plotly_geometry(clad_r_mm, a_mm, b_mm, ecc_mm):
    theta = [2 * math.pi * i / 200 for i in range(201)]
    cx = [clad_r_mm * math.cos(t) for t in theta]
    cy = [clad_r_mm * math.sin(t) for t in theta]
    fx0 = [a_mm * math.cos(t) for t in theta]
    fy0 = [b_mm * math.sin(t) for t in theta]
    fxe = [ecc_mm + a_mm * math.cos(t) for t in theta]
    fye = [b_mm * math.sin(t) for t in theta]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", name="cladding inner", line=dict(color="red", width=2)))
    fig.add_trace(go.Scatter(x=fx0, y=fy0, mode="lines", name="concentric fuel", line=dict(dash="dash", color="blue")))
    fig.add_trace(go.Scatter(x=fxe, y=fye, mode="lines", name="eccentric fuel", line=dict(color="green", width=2)))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", name="clad center", marker=dict(symbol="x", size=10, color="red")))
    fig.add_trace(go.Scatter(x=[ecc_mm], y=[0], mode="markers", name="fuel center", marker=dict(size=8, color="green")))
    fig.update_layout(
        title="Fuel-cladding cross section (interactive)",
        xaxis_title="x / mm", yaxis_title="y / mm",
        height=520, yaxis=dict(scaleanchor="x", scaleratio=1),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


# ============================================================
# HTML 报告生成
# ============================================================

def generate_html_report(context):
    """根据上下文字典生成自包含 HTML 报告字符串。"""
    c = context
    rows = "".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in c["key_metrics"].items()
    )
    risk_color = {"low": "#2e7d32", "medium": "#f9a825", "high": "#c62828"}.get(
        c["main_level"], "#555"
    )
    interp = "".join(f"<li>{line}</li>" for line in c["interpretation_lines"])
    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>FUEL-X Analysis Report — {c['case_name']}</title>
<style>
body{{font-family:'Segoe UI',Arial,sans-serif;max-width:900px;margin:20px auto;padding:0 20px;color:#222}}
h1{{color:#1565c0;border-bottom:3px solid #1565c0;padding-bottom:8px}}
h2{{color:#0d47a1;margin-top:28px;border-left:4px solid #1565c0;padding-left:10px}}
table{{border-collapse:collapse;width:100%;margin:12px 0}}
th,td{{border:1px solid #ccc;padding:8px 12px;text-align:left}}
th{{background:#e3f2fd}}
.status{{display:inline-block;padding:6px 16px;border-radius:4px;color:#fff;font-weight:bold;background:{risk_color}}}
.meta{{color:#666;font-size:0.9em}}
ul{{line-height:1.8}}
.disclaimer{{background:#fff3e0;border-left:4px solid #ff9800;padding:10px 16px;margin:20px 0;font-size:0.9em}}
</style></head><body>
<h1>FUEL-X 燃料元件分析报告</h1>
<p class="meta">Generated: {c['timestamp']} | Software: FUEL-X {c['version']} | Case: {c['case_name']}</p>
<p>Status: <span class="status">{c['main_status']}</span></p>
<h2>1. 关键参数与结果</h2>
<table>{rows}</table>
<h2>2. 结果解读</h2>
<ul>{interp}</ul>
<h2>3. 几何参数</h2>
<table>
<tr><td>燃料材料</td><td>{c['fuel_material']}</td></tr>
<tr><td>燃料形状</td><td>{c['fuel_slug_shape']} (a/b={c['axis_ratio']:.2f})</td></tr>
<tr><td>Smeared density</td><td>{c['smeared_density']:.1f}%</td></tr>
<tr><td>包壳内半径</td><td>{c['clad_r']:.4f} mm</td></tr>
<tr><td>偏心量</td><td>{c['ecc']:.4f} mm</td></tr>
<tr><td>bond/gap medium</td><td>{c['bond_medium']}</td></tr>
</table>
<div class="disclaimer">
<b>免责声明：</b>本报告由 FUEL-X 简化周向筛查模型自动生成，结果用于参数趋势识别和高保真计算前的工况筛选，
不能替代三维有限元燃料性能分析（如 BISON/MOOSE）或燃料安全评价结论。
</div>
</body></html>"""
    return html


# ============================================================
# 页面配置
# ============================================================

st.set_page_config(page_title="FUEL-X Enhanced", layout="wide")
st.title(f"{APP_NAME} Enhanced")
st.caption(f"{APP_FULL_NAME} | Version {APP_VERSION} | 增强实验版")

st.warning(
    f"{APP_NAME} 是 {MODEL_LEVEL}。增强版新增温度依赖物性后处理估算、swelling 驱动 gap closure 筛查、"
    "包壳导热温降估算、参数扫描、多工况对比、Plotly 交互图和 HTML 报告。"
    "燃料温度依赖物性(k/E)和 swelling 为后处理诊断，不改变主算例周向温度/应力结果；"
    "HT9 包壳温度依赖热导率仅用于包壳外壁温度估算；不能替代 BISON/MOOSE 等高保真工具。"
)

gap_thickness = core_gap_thickness


@st.cache_data
def build_profile(
    model_name, eccentricity, fuel_radius, clad_inner_radius,
    k_gap, k_fuel, q_flux, t_clad_inner, alpha_fuel, e_fuel, nu_fuel, t_ref,
    n_theta, fuel_semi_major=None, fuel_semi_minor=None,
    conductance_model=CONDUCTANCE_MODEL_EQUIVALENT,
    jump_distance=0.0, roughness_correction=0.0,
):
    return core_build_profile(
        model_name=model_name, eccentricity=eccentricity,
        equivalent_radius=fuel_radius, clad_inner_radius=clad_inner_radius,
        k_bond_or_gap=k_gap, k_fuel=k_fuel, q_surface=q_flux,
        t_clad_inner=t_clad_inner, alpha_fuel=alpha_fuel, e_fuel_pa=e_fuel,
        nu_fuel=nu_fuel, t_ref=t_ref, n_theta=n_theta,
        fuel_semi_major=fuel_semi_major, fuel_semi_minor=fuel_semi_minor,
        conductance_model=conductance_model,
        jump_distance=jump_distance, roughness_correction=roughness_correction,
    )


def widget_key(base):
    # key 带 case_apply_counter：点击 Apply case 后 counter+1，
    # 所有 widget key 变化，Streamlit 会用新的 value= 重新初始化，保证参数真正刷新
    return f"fuelx_{base}_{st.session_state.get('case_apply_counter', 0)}"


# ============================================================
# 侧边栏（expander 分组）
# ============================================================

st.sidebar.header("输入参数")

# case_apply_counter 初始化
if "case_apply_counter" not in st.session_state:
    st.session_state["case_apply_counter"] = 0
# upload_clear_counter：清除导入 case 时重置 file_uploader，避免文件"去而复返"
if "upload_clear_counter" not in st.session_state:
    st.session_state["upload_clear_counter"] = 0

# ---- Case preset ----
with st.sidebar.expander("Case preset 工况管理", expanded=True):
    # load_case_presets() 可能返回 dict 或 list，统一成 list[dict]
    _preset_raw = load_case_presets()
    if isinstance(_preset_raw, dict):
        preset_options = []
        for _pname, _pcase in _preset_raw.items():
            if isinstance(_pcase, dict):
                _c = _pcase.copy()
                _c.setdefault("case_name", _pname)
                _c.setdefault("label", _pname)
                preset_options.append(_c)
    elif isinstance(_preset_raw, list):
        preset_options = _preset_raw
    else:
        preset_options = []

    preset_labels = ["(none) 手动输入"]
    if preset_options:
        preset_labels.extend([p.get("label", p.get("case_name", "preset")) for p in preset_options])
    selected_preset_label = st.selectbox("选择已有 case preset", preset_labels)
    selected_preset = None
    if selected_preset_label != "(none) 手动输入" and preset_options:
        for p in preset_options:
            if p.get("label", p.get("case_name", "")) == selected_preset_label:
                selected_preset = p
                break

    uploaded_file = st.file_uploader(
        "Import case JSON", type=["json"],
        key=f"case_upload_{st.session_state['upload_clear_counter']}")
    imported_case = None
    if uploaded_file is not None:
        try:
            # getvalue() 比 read() 更能承受 rerun
            imported_case = json.loads(uploaded_file.getvalue().decode("utf-8"))
            if not isinstance(imported_case, dict):
                raise ValueError("JSON 顶层必须是对象(dict)。")
            if "parameters" not in imported_case:
                raise ValueError("缺少顶层 'parameters' 字段，不是有效的 FUEL-X case。")
            # 向后兼容：旧版导出可能缺 description / case_name，补默认而非拒绝
            imported_case.setdefault(
                "description", "Imported FUEL-X case (legacy, no description).")
            imported_case.setdefault(
                "case_name", uploaded_file.name.rsplit(".", 1)[0])
            validate_case(imported_case)
            st.session_state["imported_case_data"] = imported_case
            st.success(f"已加载: {imported_case.get('case_name', 'unknown')}")
        except Exception as e:
            st.error(f"JSON 解析/校验失败: {e}")
            imported_case = None

    # Apply 按钮：强制所有 widget 用选中 case 的参数重新初始化
    _has_case_source = (
        selected_preset is not None
        or imported_case is not None
        or "imported_case_data" in st.session_state
    )
    _bcol1, _bcol2 = st.columns(2)
    if _bcol1.button("Apply / reset", type="primary", use_container_width=True,
                     disabled=not _has_case_source):
        st.session_state["case_apply_counter"] += 1
        st.rerun()
    if _bcol2.button("清除导入 case", use_container_width=True,
                     disabled="imported_case_data" not in st.session_state):
        st.session_state.pop("imported_case_data", None)
        st.session_state["upload_clear_counter"] += 1
        st.session_state["case_apply_counter"] += 1
        st.rerun()
    st.caption(f"当前 apply 计数: {st.session_state['case_apply_counter']}")

_preset_params = {}
if selected_preset is not None:
    _preset_params = selected_preset.get("parameters", selected_preset)
elif imported_case is not None:
    _preset_params = imported_case.get("parameters", imported_case)
elif "imported_case_data" in st.session_state:
    _ic = st.session_state["imported_case_data"]
    _preset_params = _ic.get("parameters", _ic)


def _pp(key, default):
    return _preset_params.get(key, default)


# ---- 材料组 ----
with st.sidebar.expander("材料 Material", expanded=False):
    material_names = list(FUEL_LIBRARY.keys())
    _fm_idx = 0
    _fm_preset = _pp("fuel_material", None)
    if _fm_preset in material_names:
        _fm_idx = material_names.index(_fm_preset)
    fuel_material = st.selectbox(
        "燃料材料", material_names, index=_fm_idx,
        key=widget_key("fuel_material"))

    # Zr 成分仅对金属燃料有意义（Matthews Eq.19/24 中 X_Zr 为重量分数，已核对原文）
    zr_wt_pct = float(_pp("zr_wt_pct", 10.0))
    if fuel_material == "metallic U-Zr":
        zr_wt_pct = st.number_input(
            "U-Zr 中 Zr 含量 / wt.%",
            value=zr_wt_pct,
            min_value=0.0, max_value=30.0, step=0.5,
            key=widget_key("zr_wt_pct"),
            help="输入为 U-Zr 名义 Zr 含量 wt.%。热导率 Eq.19 使用重量分数；"
                 "弹性模量 Eq.24 内部会自动换算为原子分数。U-10Zr=10，U-5Zr=5。")

    mat = FUEL_LIBRARY.get(fuel_material, {})
    # 兼容两套字段名：k_fuel/k, alpha_fuel/alpha, E_fuel_GPa/E_GPa, nu_fuel/nu
    default_k = mat.get("k_fuel", mat.get("k", 15.0))
    default_alpha = mat.get("alpha_fuel", mat.get("alpha", 1.5e-5))
    default_E = mat.get("E_fuel_GPa", mat.get("E_GPa", 80.0))
    default_nu = mat.get("nu_fuel", mat.get("nu", mat.get("poisson_ratio", 0.35)))

    if st.session_state.get("_last_fuel_material_for_properties") != fuel_material:
        # 优先用 case preset/import 的值，否则用材料库默认值
        st.session_state[widget_key(f"k_fuel_{fuel_material}")] = float(_pp("k_fuel", default_k))
        st.session_state[widget_key(f"alpha_fuel_{fuel_material}")] = float(_pp("alpha_fuel", default_alpha))
        st.session_state[widget_key(f"E_fuel_GPa_{fuel_material}")] = float(_pp("E_fuel_GPa", default_E))
        st.session_state[widget_key(f"nu_fuel_{fuel_material}")] = float(_pp("nu_fuel", default_nu))
        st.session_state["_last_fuel_material_for_properties"] = fuel_material

    k_fuel = st.number_input("k_fuel / W/m/K", value=float(_pp("k_fuel", default_k)),
                             key=widget_key(f"k_fuel_{fuel_material}"), format="%.4f")
    alpha_fuel = st.number_input("alpha_fuel / 1/K", value=float(_pp("alpha_fuel", default_alpha)),
                                 key=widget_key(f"alpha_fuel_{fuel_material}"), format="%.6e")
    e_fuel_gpa = st.number_input("E_fuel / GPa", value=float(_pp("E_fuel_GPa", default_E)),
                                 key=widget_key(f"E_fuel_GPa_{fuel_material}"), format="%.2f")
    nu_fuel = st.number_input("Poisson ratio", value=float(_pp("nu_fuel", default_nu)),
                              key=widget_key(f"nu_fuel_{fuel_material}"), min_value=0.0, max_value=0.5,
                              step=0.01, format="%.2f")

    # 材料来源标注
    _mat_src = TEMP_DEPENDENT_K.get(fuel_material, {}).get("source", "用户自定义 / FUEL_LIBRARY")
    st.caption(f"物性参考: {_mat_src}")

    use_temp_dependent_k = st.checkbox(
        "显示温度依赖 k 后处理估算（不改变主结果）",
        value=bool(_pp("use_temp_dependent_k", False)),
        key=widget_key("use_temp_dependent_k"),
        help="仅估算不同温度下 k_fuel 的变化量级，主算例仍用常数 k。精确耦合需在 core 层迭代。"
    )

    # 包壳材料
    _clad_names = list(CLADDING_LIBRARY.keys())
    _clad_preset = _pp("clad_material_name", "HT9")
    _clad_idx = _clad_names.index(_clad_preset) if _clad_preset in _clad_names else 0
    clad_material_name = st.selectbox(
        "包壳材料（增强）", _clad_names, index=_clad_idx,
        key=widget_key("clad_material_name"))
    clad_mat = CLADDING_LIBRARY[clad_material_name]
    clad_thickness_mm = st.number_input(
        "包壳厚度 / mm",
        value=float(_pp("clad_thickness_mm", clad_mat["thickness_mm"])),
        min_value=0.1, max_value=2.0, step=0.05, format="%.2f",
        key=widget_key("clad_thickness_mm"))
    k_clad = st.number_input(
        "包壳热导率 / W/m/K",
        value=float(_pp("k_clad", clad_mat["k"])),
        min_value=1.0, max_value=100.0, step=1.0, format="%.1f",
        key=widget_key("k_clad"))
    st.caption(f"包壳参考: {clad_mat['source']}")

# ---- 几何组 ----
with st.sidebar.expander("几何 Geometry", expanded=True):
    clad_inner_radius_mm = st.number_input(
        "包壳内半径 / mm", value=float(_pp("clad_inner_radius_mm", 6.75)),
        min_value=1.0, max_value=20.0, step=0.01, format="%.4f",
        key=widget_key("clad_inner_radius"))

    geometry_mode = st.radio(
        "燃料尺寸输入方式",
        ["target smeared density", "manual fuel radius"],
        index=0 if _pp("geometry_mode", "target smeared density") == "target smeared density" else 1,
        key=widget_key("geometry_mode"),
    )

    target_smeared_density_percent = None
    fuel_radius_mm = float(_pp("equivalent_fuel_radius_mm", 5.8457))
    if geometry_mode == "target smeared density":
        target_smeared_density_percent = st.slider(
            "Target smeared density / %", min_value=50.0, max_value=95.0,
            value=float(_pp("target_smeared_density_percent", 75.0)), step=0.5,
            key=widget_key("target_smeared_density"))
        fuel_radius_mm = clad_inner_radius_mm * math.sqrt(target_smeared_density_percent / 100.0)
        st.caption(f"反算等效燃料半径 = {fuel_radius_mm:.4f} mm")
    else:
        fuel_radius_mm = st.number_input(
            "等效燃料半径 / mm", value=fuel_radius_mm,
            min_value=1.0, max_value=clad_inner_radius_mm - 0.01, step=0.001, format="%.4f",
            key=widget_key("fuel_radius_mm"))

    fuel_slug_shape = st.radio(
        "Fuel slug shape", ["circular", "elliptical"],
        index=0 if _pp("fuel_slug_shape", "circular") == "circular" else 1,
        key=widget_key("fuel_slug_shape"),
    )
    ellipse_axis_ratio = 1.0
    fuel_semi_major_mm = fuel_radius_mm
    fuel_semi_minor_mm = fuel_radius_mm
    if fuel_slug_shape == "elliptical":
        ellipse_axis_ratio = st.slider(
            "Ellipse axis ratio a/b", min_value=1.00, max_value=1.50,
            value=float(_pp("ellipse_axis_ratio", 1.10)), step=0.01,
            key=widget_key("ellipse_axis_ratio"))
        fuel_semi_major_mm = fuel_radius_mm * math.sqrt(ellipse_axis_ratio)
        fuel_semi_minor_mm = fuel_radius_mm / math.sqrt(ellipse_axis_ratio)
        st.caption(f"a = {fuel_semi_major_mm:.4f} mm, b = {fuel_semi_minor_mm:.4f} mm")

    eccentricity_mm = st.slider(
        "偏心量 / mm", min_value=0.0,
        max_value=float(max(clad_inner_radius_mm - fuel_semi_major_mm + 0.5, 0.1)),
        value=float(_pp("eccentricity_mm", 0.30)), step=0.005, format="%.4f",
        key=widget_key("eccentricity_mm"))

    near_contact_threshold_mm = st.number_input(
        "Near-contact 阈值 / mm",
        value=float(_pp("near_contact_threshold_mm", 0.05)),
        min_value=0.001, max_value=1.0, step=0.005, format="%.4f",
        key=widget_key("near_contact_threshold"))

    # 实时几何预览
    if HAS_PLOTLY:
        with st.container(border=True):
            st.caption("实时几何预览")
            _preview = plotly_geometry(
                clad_inner_radius_mm, fuel_semi_major_mm, fuel_semi_minor_mm, eccentricity_mm)
            st.plotly_chart(_preview, use_container_width=True, key="sidebar_preview")

# ---- 热工边界组 ----
with st.sidebar.expander("热工边界 Thermal", expanded=False):
    bond_medium = st.radio(
        "bond/gap medium",
        ["sodium bond", "gas gap", "custom equivalent"],
        index={"sodium bond": 0, "gas gap": 1, "custom equivalent": 2}.get(
            _pp("bond_medium", "sodium bond"), 0),
        key=widget_key("bond_medium"),
    )
    if bond_medium == "sodium bond":
        try:
            k_gap = default_bond_conductivity("sodium bond")
        except (TypeError, ValueError):
            k_gap = default_bond_conductivity("sodium")
        st.caption(f"钠结合等效导热率 ≈ {k_gap:.1f} W/m/K")
    elif bond_medium == "gas gap":
        k_gap = st.number_input("气隙等效导热率 / W/m/K",
                                value=float(_pp("k_gap", 0.3)), min_value=0.01, max_value=5.0, step=0.05,
                                key=widget_key("k_gap_gas"))
    else:
        k_gap = st.number_input("自定义等效导热率 / W/m/K",
                                value=float(_pp("k_gap", 50.0)), min_value=0.1, max_value=200.0, step=1.0,
                                key=widget_key("k_gap_custom"))

    q_flux = st.number_input("包壳内壁热流密度 q'' / W/m²",
                             value=float(_pp("q_flux", 1.2e6)), min_value=0.0, step=1e5, format="%.3e",
                             key=widget_key("q_flux"))
    t_clad_inner = st.number_input("包壳内壁温度 / K",
                                   value=float(_pp("t_clad_inner", 700.0)), min_value=300.0,
                                   max_value=1500.0, step=10.0, key=widget_key("t_clad_inner"))
    t_ref = st.number_input("参考温度（零应力）/ K",
                            value=float(_pp("t_ref", 293.15)), min_value=200.0, max_value=1000.0, step=10.0,
                            key=widget_key("t_ref"))
    st.caption(
        "当前 thermal boundary 不是完整冷却剂边界；T_clad_inner 和 q'' 由用户指定，"
        "仅用于包壳导热温降估算，尚未与 coolant T / h 对流闭合耦合。")

# ---- 模型设置组 ----
with st.sidebar.expander("模型设置 Model", expanded=False):
    _conductance_models = [
        CONDUCTANCE_MODEL_EQUIVALENT,
        CONDUCTANCE_MODEL_SODIUM_BOND,
        CONDUCTANCE_MODEL_GAS_GAP_SIMPLIFIED,
    ]
    try:
        _conductance_default = _pp("conductance_model", default_conductance_model(bond_medium))
    except TypeError:
        _conductance_default = _pp("conductance_model", default_conductance_model())
    if _conductance_default not in _conductance_models:
        _conductance_default = CONDUCTANCE_MODEL_EQUIVALENT
    conductance_model = st.selectbox(
        "Conductance model", _conductance_models,
        index=_conductance_models.index(_conductance_default),
        key=widget_key("conductance_model"),
    )
    jump_distance_mm = st.number_input(
        "Temperature jump distance / mm",
        value=float(_pp("jump_distance_mm", 0.0)), min_value=0.0, step=0.005, format="%.4f",
        key=widget_key("jump_distance"))
    roughness_correction_mm = st.number_input(
        "Roughness correction / mm",
        value=float(_pp("roughness_correction_mm", 0.0)), min_value=0.0, step=0.005, format="%.4f",
        key=widget_key("roughness"))
    n_theta = st.slider("周向离散点数", min_value=60, max_value=720,
                        value=int(_pp("n_theta", 360)), step=20,
                        key=widget_key("n_theta"))

# ---- 燃耗设置（增强）----
with st.sidebar.expander("燃耗演化 Burnup（增强）", expanded=False):
    enable_burnup = st.checkbox(
        "启用 swelling 燃耗估算",
        value=bool(_pp("enable_burnup", False)),
        key=widget_key("enable_burnup"))
    target_burnup_atpct = st.slider(
        "目标燃耗 / at.%", min_value=0.0, max_value=20.0,
        value=float(_pp("target_burnup_atpct", 5.0)), step=0.5,
        key=widget_key("target_burnup"),
        help="金属燃料典型寿期末约 2-10 at.%")
    # 蠕变诊断孔隙率：独立输入，不等同于 swelling ΔV/V
    porosity_for_creep = 0.0
    if fuel_material == "metallic U-Zr":
        porosity_for_creep = st.slider(
            "蠕变诊断孔隙率 / -",
            min_value=0.0, max_value=0.40,
            value=float(_pp("porosity_for_creep", 0.0)), step=0.01,
            key=widget_key("porosity_for_creep"),
            help="仅用于 Matthews 蠕变应变率诊断；孔隙率≠swelling ΔV/V，"
                 "后者含固体肿胀/气体肿胀/制造孔隙等，请勿直接等同。")
    st.caption("swelling 模型: " + SWELLING_MODELS.get(
        fuel_material, {}).get("source", "当前燃料无内置 swelling 参数，结果为 0"))


# ============================================================
# 单位转换 & 几何
# ============================================================

fuel_radius = fuel_radius_mm / 1000.0
fuel_semi_major = fuel_semi_major_mm / 1000.0
fuel_semi_minor = fuel_semi_minor_mm / 1000.0
clad_inner_radius = clad_inner_radius_mm / 1000.0
eccentricity = eccentricity_mm / 1000.0
near_contact_threshold = near_contact_threshold_mm / 1000.0
e_fuel = e_fuel_gpa * 1.0e9
jump_distance = jump_distance_mm / 1000.0
roughness_correction = roughness_correction_mm / 1000.0
clad_thickness = clad_thickness_mm / 1000.0

initial_gap = clad_inner_radius - fuel_semi_major
fuel_area = math.pi * fuel_semi_major * fuel_semi_minor
clad_inner_area = math.pi * clad_inner_radius ** 2
smeared_density = fuel_area / clad_inner_area
free_volume_fraction = 1.0 - smeared_density

_design_gaps = []
for _i in range(361):
    _theta = 2.0 * math.pi * _i / 360.0
    _g = gap_thickness(_theta, fuel_radius, clad_inner_radius, eccentricity,
                       fuel_semi_major, fuel_semi_minor)
    if _g is not None:
        _design_gaps.append(_g)
if _design_gaps:
    min_initial_gap = min(_design_gaps)
    max_initial_gap = max(_design_gaps)
else:
    min_initial_gap = float("nan")
    max_initial_gap = float("nan")

fuel_area_mm2 = math.pi * fuel_semi_major_mm * fuel_semi_minor_mm
clad_inner_area_mm2 = math.pi * clad_inner_radius_mm ** 2

# ============================================================
# 主界面：参数指标
# ============================================================

st.subheader("材料参数")
col1, col2, col3, col4 = st.columns(4)
col1.metric("燃料材料", fuel_material)
col2.metric("k_fuel", f"{k_fuel:.2f} W/m/K")
col3.metric("alpha_fuel", f"{alpha_fuel:.2e} 1/K")
col4.metric("E_fuel", f"{e_fuel_gpa:.1f} GPa")

st.subheader("几何检查")
col1, col2, col3, col4 = st.columns(4)
col1.metric("centered 初始 gap", f"{initial_gap * 1000:.4f} mm")
col2.metric("偏心量", f"{eccentricity_mm:.4f} mm")
col3.metric("等效燃料半径", f"{fuel_radius_mm:.4f} mm")
col4.metric("包壳内半径", f"{clad_inner_radius_mm:.4f} mm")

col1, col2, col3, col4 = st.columns(4)
col1.metric("fuel slug shape", fuel_slug_shape)
col2.metric("axis ratio a/b", f"{ellipse_axis_ratio:.2f}")
col3.metric("semi-major a", f"{fuel_semi_major_mm:.4f} mm")
col4.metric("semi-minor b", f"{fuel_semi_minor_mm:.4f} mm")

st.subheader("燃料元件基本设计指标")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Smeared density", f"{smeared_density * 100:.1f} %")
col2.metric("Free volume", f"{free_volume_fraction * 100:.1f} %")
col3.metric("燃料截面积", f"{fuel_area_mm2:.3f} mm²")
col4.metric("包壳内截面积", f"{clad_inner_area_mm2:.3f} mm²")

col1, col2, col3 = st.columns(3)
col1.metric("最小初始 gap", f"{min_initial_gap * 1000:.4f} mm")
col2.metric("最大初始 gap", f"{max_initial_gap * 1000:.4f} mm")
col3.metric("bond/gap medium", bond_medium)

if min_initial_gap <= 0:
    st.error("局部最小 gap ≤ 0，fuel slug 已与包壳初始接触或重叠。请减小偏心量或 axis ratio。")

# ============================================================
# 核心计算
# ============================================================

df_con = build_profile(
    "centered", 0.0, fuel_radius, clad_inner_radius,
    k_gap, k_fuel, q_flux, t_clad_inner, alpha_fuel, e_fuel, nu_fuel, t_ref,
    n_theta, fuel_semi_major, fuel_semi_minor,
    conductance_model, jump_distance, roughness_correction)

df_ecc = build_profile(
    "eccentric", eccentricity, fuel_radius, clad_inner_radius,
    k_gap, k_fuel, q_flux, t_clad_inner, alpha_fuel, e_fuel, nu_fuel, t_ref,
    n_theta, fuel_semi_major, fuel_semi_minor,
    conductance_model, jump_distance, roughness_correction)

df_all = pd.concat([df_con, df_ecc], ignore_index=True)
sum_con = core_summarize_profile(df_con)
sum_ecc = core_summarize_profile(df_ecc)

risk_df = df_ecc[df_ecc["theta_deg"] < 360.0].copy()
if risk_df.empty:
    risk_df = df_ecc.copy()

min_gap_row = risk_df.loc[risk_df["gap_mm"].idxmin()]
max_gap_row = risk_df.loc[risk_df["gap_mm"].idxmax()]
max_temp_row = risk_df.loc[risk_df["T_fuel_center_est_K"].idxmax()]
max_stress_row = risk_df.loc[risk_df["constrained_thermal_stress_MPa"].idxmax()]
min_gap_mm = float(min_gap_row["gap_mm"])
max_center_temp_K = float(max_temp_row["T_fuel_center_est_K"])

main_status = core_gap_status(min_gap_m=min_gap_mm / 1000.0,
                              near_contact_threshold_m=near_contact_threshold)
if min_initial_gap <= 0.0:
    main_status = "initial contact / invalid"
    min_gap_mm = float(min_initial_gap) * 1000.0

# ---- shape comparison / boundary / sensitivity ----
compact_shape_cases = [("circle", 1.00), ("mild ellipse", 1.10), ("strong ellipse", 1.20)]

comparison_df = build_shape_comparison_table(
    equivalent_radius=fuel_radius, clad_inner_radius=clad_inner_radius,
    current_eccentricity=eccentricity, near_contact_threshold=near_contact_threshold,
    k_bond_or_gap=k_gap, k_fuel=k_fuel, q_surface=q_flux, t_clad_inner=t_clad_inner,
    alpha_fuel=alpha_fuel, e_fuel_pa=e_fuel, nu_fuel=nu_fuel, t_ref=t_ref,
    n_theta=n_theta, shape_cases=compact_shape_cases,
    conductance_model=conductance_model,
    jump_distance=jump_distance, roughness_correction=roughness_correction)

boundary_df = build_safe_boundary_table(
    equivalent_radius=fuel_radius, clad_inner_radius=clad_inner_radius,
    current_eccentricity=eccentricity, near_contact_threshold=near_contact_threshold,
    shape_cases=compact_shape_cases)

contact_ecc_limit = clad_inner_radius - fuel_semi_major
max_ecc_sens = max(contact_ecc_limit * 0.95, 0.0) if contact_ecc_limit > 0 else 0.0

sens_df = build_eccentricity_sensitivity_table(
    equivalent_radius=fuel_radius, clad_inner_radius=clad_inner_radius,
    max_eccentricity=max_ecc_sens, k_bond_or_gap=k_gap, k_fuel=k_fuel,
    q_surface=q_flux, t_clad_inner=t_clad_inner, alpha_fuel=alpha_fuel,
    e_fuel_pa=e_fuel, nu_fuel=nu_fuel, t_ref=t_ref, n_theta=n_theta,
    fuel_semi_major=fuel_semi_major, fuel_semi_minor=fuel_semi_minor, n_ecc=30,
    conductance_model=conductance_model,
    jump_distance=jump_distance, roughness_correction=roughness_correction)

# ============================================================
# 增强物理计算
# ============================================================

# 1. 温度依赖热导率 + 弹性模量（Matthews 2023 文献值，后处理诊断）
tdk_note = ""
# zr_wt_pct 从侧边栏 widget 来；Matthews Eq.19/24 中 X_Zr 为重量分数（原文已核对）
if use_temp_dependent_k:
    k_at_maxT = temp_dependent_k(fuel_material, max_center_temp_K, k_fuel, zr_wt_pct)
    k_at_minT = temp_dependent_k(fuel_material, t_clad_inner, k_fuel, zr_wt_pct)
    e_at_maxT = temp_dependent_E_uzr(max_center_temp_K, zr_wt_pct) if fuel_material == "metallic U-Zr" else None
    if fuel_material == "metallic U-Zr":
        _tdk_model_name = "Matthews(2023) U-Zr 文献模型"
    elif fuel_material == "UO2":
        _tdk_model_name = "UO2 简化 1/k=A+B·T 后处理模型"
    else:
        _tdk_model_name = "当前材料未配置温度依赖文献模型，返回用户输入常数"
    tdk_note = (
        f"{_tdk_model_name}：最高中心温度 {max_center_temp_K:.0f} K 时 "
        f"k≈{k_at_maxT:.1f} W/m/K"
        + (f"、E≈{e_at_maxT:.0f} GPa" if e_at_maxT else "")
        + f"；{t_clad_inner:.0f} K 时 k≈{k_at_minT:.1f} W/m/K。"
        "主结果仍基于用户输入常数，此处为文献模型偏差诊断；精确耦合需在 core 层迭代。")

# 2. 包壳外壁温度（HT9 用 Matthews Table 3 温度依赖热导率，其余用用户 k_clad）
_k_clad_eff = cladding_k_temp(clad_material_name, t_clad_inner, k_clad)
t_clad_outer = cladding_outer_temp(
    t_clad_inner, q_flux, clad_inner_radius, clad_thickness, _k_clad_eff)
clad_drop = t_clad_inner - t_clad_outer

# 3. swelling / gap closure
swelling_dv = 0.0
closure_burnup = float("nan")
swollen_a_mm = fuel_semi_major_mm
swollen_min_gap_mm = min_gap_mm
if enable_burnup:
    swelling_dv = swelling_volume_fraction(fuel_material, target_burnup_atpct)
    swollen_a_mm = swollen_radius(fuel_semi_major_mm, swelling_dv)
    swollen_min_gap_mm = min_gap_mm - (swollen_a_mm - fuel_semi_major_mm)
    closure_burnup = estimate_gap_closure_burnup(
        fuel_material, fuel_radius_mm, min_gap_mm, ellipse_axis_ratio)

# 3b. 蠕变应变率估算（仅 metallic U-Zr；Matthews Eq.27）
# 单位口径已按 Matthews 2023 原文：裂变率密度 fissions/m^3/s、应力 MPa、应变率 1/s
creep_rate = 0.0
creep_phase = "N/A（仅金属燃料）"
_creep_sigma_proxy = 0.0
_frate = 0.0
creep_relax_hours = float("inf")
creep_parts = {}
if fuel_material == "metallic U-Zr":
    # 注意：这是 FUEL-X 简化 constrained thermal stress proxy，
    # 不是真实接触压力，也不是高保真 FE von Mises 应力
    _creep_sigma_proxy = float(max_stress_row["constrained_thermal_stress_MPa"])
    _frate = fission_rate_density(q_flux, fuel_radius)
    creep_rate, creep_parts, creep_phase = creep_strain_rate(
        max_center_temp_K, max(0.0, _creep_sigma_proxy), porosity_for_creep, _frate)
    creep_relax_hours = (0.01 / creep_rate / 3600.0) if creep_rate > 1e-30 else float("inf")

# 4. 风险等级
main_level = {"initial contact / invalid": "high", "near-contact": "medium"}.get(main_status, "low")

# ============================================================
# 解读文本
# ============================================================

interpretation_lines = [
    f"当前主算例 {fuel_slug_shape}，smeared density {smeared_density*100:.1f}%，"
    f"偏心 {eccentricity_mm:.4f} mm，最小 gap {min_gap_mm:.4f} mm，状态 {main_status}。",
    f"最小 gap 位于 θ={float(min_gap_row['theta_deg']):.1f}°，"
    f"最高中心温度 {max_center_temp_K:.1f} K 位于 θ={float(max_temp_row['theta_deg']):.1f}°。",
]
if use_temp_dependent_k and tdk_note:
    interpretation_lines.append(tdk_note)
interpretation_lines.append(
    f"包壳外壁温度估算 {t_clad_outer:.1f} K（温降 {clad_drop:.1f} K），"
    f"包壳材料 {clad_material_name}，厚度 {clad_thickness_mm:.2f} mm。")
if enable_burnup:
    interpretation_lines.append(
        f"燃耗 {target_burnup_atpct:.1f} at.% 时体积肿胀 ΔV/V={swelling_dv*100:.1f}%，"
        f"肿胀后最小 gap ≈ {swollen_min_gap_mm:.4f} mm；"
        + (f"估算 gap closure 燃耗 ≈ {closure_burnup:.1f} at.%。"
           if not math.isnan(closure_burnup) else "当前材料无内置 swelling 参数。"))


# ============================================================
# Tabs
# ============================================================

tabs = st.tabs([
    "Overview 总览", "Main result 主算例", "Shape comparison 形状对比",
    "Safe boundary 安全边界", "Sensitivity 敏感性", "Geometry 几何",
    "Parametric scan 参数扫描", "Multi-case 多工况对比",
    "Burnup 燃耗演化", "Verification 验证", "Report 报告", "Data 数据",
])

# ---- Tab 0: Overview ----
with tabs[0]:
    st.subheader("Overview 总览")
    if fuel_material in ["UO2", "MOX"] and bond_medium == "sodium bond":
        st.warning(
            "当前为 UO2/MOX + sodium bond 组合。可用于等效传热参数测试，"
            "但不应直接解释为常规氧化物燃料棒工况；常规 UO2/MOX 通常采用 "
            "gas gap 或相应间隙传热模型。")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fuel material", fuel_material)
    c2.metric("Smeared density", f"{smeared_density*100:.1f}%")
    c3.metric("Main status", main_status)
    c4.metric("Min gap", f"{min_gap_mm:.4f} mm")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Max center T", f"{max_center_temp_K:.1f} K")
    c2.metric("Clad outer T", f"{t_clad_outer:.1f} K")
    c3.metric("Eccentricity", f"{eccentricity_mm:.4f} mm")
    c4.metric("Axis ratio", f"{ellipse_axis_ratio:.2f}")

    st.markdown("### 风险判断")
    if main_level == "high":
        st.error(f"主算例：{main_status}")
    elif main_level == "medium":
        st.warning(f"主算例：{main_status}")
    else:
        st.success(f"主算例：{main_status}")

    # 风险判据透明化
    with st.expander("风险判据详情（阈值/触发参数/来源）"):
        st.markdown(f"""
| 判据 | 阈值 | 当前值 | 结果 |
|------|------|--------|------|
| initial contact | min gap ≤ 0 | {min_gap_mm:.4f} mm | {"触发" if min_gap_mm <= 0 else "未触发"} |
| near-contact | min gap ≤ {near_contact_threshold_mm:.4f} mm | {min_gap_mm:.4f} mm | {"触发" if 0 < min_gap_mm <= near_contact_threshold_mm else "未触发"} |
| open gap | min gap > {near_contact_threshold_mm:.4f} mm | {min_gap_mm:.4f} mm | {"满足" if min_gap_mm > near_contact_threshold_mm else "不满足"} |

- **near-contact 阈值**：用户可在侧边栏调整，默认 {0.05:.4f} mm，用于筛查潜在 first-contact 候选区
- **initial contact**：几何硬约束，min gap ≤ 0 表示燃料与包壳已重叠
- **判据来源**：工程筛查经验值，非安全限值；精确接触判断需高保真力学计算

> **文献提示（Paaren et al., Annals of Nuclear Energy, 2021）**：
> near-contact/invalid 是**几何筛查指标，不应直接等同于包壳失效**。该研究的 BISON 结果表明，
> 对于其研究工况（75% smeared density），燃料偏心和椭圆化会显著改变局部接触与应力分布，
> 但金属燃料蠕变、空腔让位、气腔压力等燃耗相关机制会进一步影响最终失效模式。
> FUEL-X 当前仅提供蠕变应变率后处理诊断（金属燃料），尚未将蠕变反馈耦合到
> gap closure、接触压力和应力重分布计算，因此几何风险判断仍偏保守，具体数值不应外推为通用结论。
""")

    st.markdown("### 增强物理结果")
    c1, c2, c3 = st.columns(3)
    c1.metric("包壳外壁温度", f"{t_clad_outer:.1f} K", f"ΔT={clad_drop:.1f} K")
    if enable_burnup:
        c2.metric("肿胀 ΔV/V", f"{swelling_dv*100:.1f}%", f"@{target_burnup_atpct:.1f}at.%")
        c3.metric("肿胀后 min gap", f"{swollen_min_gap_mm:.4f} mm")
    else:
        c2.metric("肿胀 ΔV/V", "未启用")
        c3.metric("gap closure 燃耗", "未启用")
    st.caption(
        f"包壳外壁温度采用有效热导率 k_clad,eff = {_k_clad_eff:.2f} W/m/K；"
        "HT9 用 Matthews Table 3 温度依赖多项式（侧边栏 k_clad 不参与），"
        "15-15Ti/custom 用侧边栏输入常数。")
    if enable_burnup:
        st.caption(
            "gap closure 燃耗仅为基于简化各向同性肿胀的一阶筛查指标（first-order indicator），"
            "不是预测性燃耗限值；真实闭合方向受椭圆方位、蠕变和接触反馈影响。")

    # 蠕变诊断（Matthews Eq.27，仅金属燃料）
    if fuel_material == "metallic U-Zr":
        st.markdown("**蠕变诊断（Matthews Eq.27，仅金属燃料）**")
        cc1, cc2, cc3, cc4 = st.columns(4)
        cc1.metric("相区", creep_phase)
        cc2.metric("蠕变应变率", f"{creep_rate:.2e} /s")
        cc3.metric("1%应变时间",
                   f"{creep_relax_hours:.1f} h" if creep_relax_hours < 1e9 else "极长")
        cc4.metric("热应力 proxy", f"{_creep_sigma_proxy:.1f} MPa")
        st.caption(
            f"单位口径按 Matthews 2023 原文：裂变率密度 Ḟ≈{_frate:.2e} fissions/m³/s、"
            "应力 MPa、应变率 1/s；孔隙率取侧边栏独立输入（不等同 swelling）。"
            "【应力为 FUEL-X 简化 constrained thermal stress proxy，"
            "不是真实接触压力或高保真有限元 von Mises 应力】。"
            "应变率越高、特征时间越短，燃料越易通过蠕变让位降低接触应力"
            "（Paaren 2021 自缓解机制）。此为后处理诊断，未耦合到 gap/接触应力迭代。")
    else:
        st.caption("当前燃料未启用 Matthews 金属燃料蠕变诊断；"
                   "该模型仅适用于 metallic U-Zr / U-Pu-Zr 筛查，UO2/MOX 蠕变机制不同。")

    if use_temp_dependent_k:
        st.info(tdk_note)
    st.caption(
        "包壳外壁温度以用户输入的包壳内壁温度为边界，仅计算包壳导热温降；"
        "尚未与冷却剂对流边界（coolant T / h）闭合耦合。")

    st.markdown("### Result interpretation")
    for i, line in enumerate(interpretation_lines, 1):
        st.markdown(f"**{i}.** {line}")

    st.info("FUEL-X 为筛查级工具，结果不能替代 BISON/MOOSE 三维有限元分析或燃料安全评价。")

# ---- Tab 1: Main result ----
with tabs[1]:
    st.subheader("Main result 主算例结果")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("gap 周向差值（偏心）", f"{sum_ecc['gap_diff']:.4f} mm")
    c2.metric("中心温差（偏心）", f"{sum_ecc['tc_diff']:.2f} K")
    c3.metric("径向膨胀差值", f"{sum_ecc['u_diff']:.6f} mm")
    c4.metric("热应力差值", f"{sum_ecc['stress_diff']:.2f} MPa")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("最小 gap 角", f"{float(min_gap_row['theta_deg']):.1f}°")
    c2.metric("最大 gap 角", f"{float(max_gap_row['theta_deg']):.1f}°")
    c3.metric("最高温角", f"{float(max_temp_row['theta_deg']):.1f}°")
    c4.metric("最大应力角", f"{float(max_stress_row['theta_deg']):.1f}°")

    # gap plot
    if HAS_PLOTLY:
        fig_gap = go.Figure()
        fig_gap.add_trace(go.Scatter(x=df_con["theta_deg"], y=df_con["gap_mm"], name="centered", mode="lines"))
        fig_gap.add_trace(go.Scatter(x=df_ecc["theta_deg"], y=df_ecc["gap_mm"], name="eccentric", mode="lines"))
        fig_gap.add_hline(y=near_contact_threshold_mm, line_dash="dash", line_color="orange",
                          annotation_text=f"near-contact {near_contact_threshold_mm:.3f}mm")
        fig_gap.update_layout(title="Gap thickness: centered vs eccentric",
                              xaxis_title="θ / degree", yaxis_title="gap / mm", height=380)
        st.plotly_chart(fig_gap, use_container_width=True)

    # temperature plot
    fig_t = go.Figure()
    fig_t.add_trace(go.Scatter(x=df_con["theta_deg"], y=df_con["T_fuel_center_est_K"], name="centered"))
    fig_t.add_trace(go.Scatter(x=df_ecc["theta_deg"], y=df_ecc["T_fuel_center_est_K"], name="eccentric"))
    fig_t.update_layout(title="Fuel center temperature", xaxis_title="θ / degree",
                        yaxis_title="T / K", height=380)
    st.plotly_chart(fig_t, use_container_width=True)

# ---- Tab 2: Shape comparison ----
with tabs[2]:
    st.subheader("Shape comparison 形状对比")
    st.dataframe(comparison_df.style.format({
        "axis_ratio": "{:.2f}", "min_gap_mm": "{:.4f}", "gap_diff_mm": "{:.4f}",
        "temp_diff_K": "{:.2f}", "max_center_temp_K": "{:.2f}", "max_stress_MPa": "{:.2f}"}),
        width="stretch")
    avail = comparison_df[comparison_df["status"].isin(["open gap", "near-contact"])]
    if not avail.empty and HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=avail["axis_ratio"], y=avail["gap_diff_mm"],
                                 mode="lines+markers", name="gap diff"))
        fig.update_layout(title="Shape effect on gap non-uniformity",
                          xaxis_title="a/b", yaxis_title="gap diff / mm", height=350)
        st.plotly_chart(fig, use_container_width=True)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=avail["axis_ratio"], y=avail["temp_diff_K"],
                                  mode="lines+markers", name="temp diff"))
        fig2.update_layout(title="Shape effect on temperature non-uniformity",
                           xaxis_title="a/b", yaxis_title="ΔT / K", height=350)
        st.plotly_chart(fig2, use_container_width=True)

# ---- Tab 3: Safe boundary ----
with tabs[3]:
    st.subheader("Safe boundary 安全边界")
    st.dataframe(boundary_df.style.format({
        "axis_ratio": "{:.2f}", "near_contact_boundary_ecc_mm": "{:.4f}",
        "contact_boundary_ecc_mm": "{:.4f}", "margin_to_near_contact_mm": "{:.4f}",
        "margin_to_contact_mm": "{:.4f}"}), width="stretch")
    if HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=boundary_df["axis_ratio"], y=boundary_df["near_contact_boundary_ecc_mm"],
                                 mode="lines+markers", name="near-contact"))
        fig.add_trace(go.Scatter(x=boundary_df["axis_ratio"], y=boundary_df["contact_boundary_ecc_mm"],
                                 mode="lines+markers", name="contact"))
        fig.add_hline(y=eccentricity_mm, line_dash="dash", annotation_text="current ecc")
        fig.update_layout(title="Safe eccentricity boundary", xaxis_title="a/b",
                          yaxis_title="ecc boundary / mm", height=380)
        st.plotly_chart(fig, use_container_width=True)

# ---- Tab 4: Sensitivity ----
with tabs[4]:
    st.subheader("Sensitivity 偏心量敏感性")
    c1, c2, c3 = st.columns(3)
    c1.metric("最大扫描偏心", f"{max_ecc_sens*1000:.4f} mm")
    c2.metric("最大温差", f"{sens_df['fuel_center_temp_diff_K'].max():.2f} K")
    c3.metric("最大热应力", f"{sens_df['max_thermal_stress_MPa'].max():.2f} MPa")
    if HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sens_df["eccentricity_mm"], y=sens_df["gap_diff_mm"],
                                 mode="lines+markers", name="gap diff"))
        fig.update_layout(title="Gap diff vs eccentricity", xaxis_title="ecc / mm",
                          yaxis_title="gap diff / mm", height=350)
        st.plotly_chart(fig, use_container_width=True)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=sens_df["eccentricity_mm"], y=sens_df["fuel_center_temp_diff_K"],
                                  mode="lines+markers", name="ΔT"))
        fig2.update_layout(title="Temperature diff vs eccentricity", xaxis_title="ecc / mm",
                           yaxis_title="ΔT / K", height=350)
        st.plotly_chart(fig2, use_container_width=True)

# ---- Tab 5: Geometry ----
with tabs[5]:
    st.subheader("Geometry 几何示意图（交互）")
    geo_fig = plotly_geometry(clad_inner_radius_mm, fuel_semi_major_mm,
                              fuel_semi_minor_mm, eccentricity_mm)
    if geo_fig:
        st.plotly_chart(geo_fig, use_container_width=True)
    st.caption("可悬停查看坐标、滚轮缩放、拖拽平移、双击复位；工具栏可导出 PNG/SVG。")

# ---- Tab 6: Parametric scan ----
with tabs[6]:
    st.subheader("Parametric scan 参数化扫描")
    st.info("自动扫描一个或两个变量，输出结果汇总表和 status 分区热力图。计算基于当前其他参数不变。")

    scan_col1, scan_col2 = st.columns(2)
    with scan_col1:
        scan_var_x = st.selectbox("X 轴扫描变量", ["eccentricity_mm", "ellipse_axis_ratio", "smeared_density_pct"],
                                  key="scan_x")
        x_min = st.number_input("X 最小值", value=0.0, key="xmin", format="%.4f")
        x_max = st.number_input("X 最大值", value=0.5, key="xmax", format="%.4f")
        x_steps = st.slider("X 步数", 5, 40, 15, key="xsteps")
    with scan_col2:
        enable_2d = st.checkbox("启用二维扫描（热力图）", value=False)
        scan_var_y = st.selectbox("Y 轴扫描变量", ["ellipse_axis_ratio", "eccentricity_mm", "smeared_density_pct"],
                                  key="scan_y")
        y_min = st.number_input("Y 最小值", value=1.0, key="ymin", format="%.4f")
        y_max = st.number_input("Y 最大值", value=1.3, key="ymax", format="%.4f")
        y_steps = st.slider("Y 步数", 3, 15, 6, key="ysteps")

    if st.button("运行参数扫描", type="primary"):
        scan_rows = []
        x_vals = [x_min + (x_max - x_min) * i / max(x_steps - 1, 1) for i in range(x_steps)]
        y_vals = [y_min + (y_max - y_min) * i / max(y_steps - 1, 1) for i in range(y_steps)] if enable_2d else [None]

        def _run_one(xv, yv):
            _ecc = eccentricity
            _ratio = ellipse_axis_ratio
            _fr = fuel_radius
            if scan_var_x == "eccentricity_mm":
                _ecc = xv / 1000.0
            elif scan_var_x == "ellipse_axis_ratio":
                _ratio = xv
            else:
                _fr = clad_inner_radius * math.sqrt(xv / 100.0)
            if enable_2d:
                if scan_var_y == "eccentricity_mm":
                    _ecc = yv / 1000.0
                elif scan_var_y == "ellipse_axis_ratio":
                    _ratio = yv
                else:
                    _fr = clad_inner_radius * math.sqrt(yv / 100.0)
            _a = _fr * math.sqrt(_ratio)
            _b = _fr / math.sqrt(_ratio)
            try:
                df = build_profile("scan", _ecc, _fr, clad_inner_radius,
                                   k_gap, k_fuel, q_flux, t_clad_inner, alpha_fuel, e_fuel,
                                   nu_fuel, t_ref, 120, _a, _b,
                                   conductance_model, jump_distance, roughness_correction)
                rdf = df[df["theta_deg"] < 360]
                mg = float(rdf["gap_mm"].min())
                mt = float(rdf["T_fuel_center_est_K"].max())
                ms = float(rdf["constrained_thermal_stress_MPa"].max())
                stt = core_gap_status(min_gap_m=mg / 1000, near_contact_threshold_m=near_contact_threshold)
                return {"x": xv, "y": yv, "min_gap_mm": mg, "max_T_K": mt,
                        "max_stress_MPa": ms, "status": stt}
            except Exception:
                return {"x": xv, "y": yv, "min_gap_mm": float("nan"), "max_T_K": float("nan"),
                        "max_stress_MPa": float("nan"), "status": "error"}

        with st.spinner("扫描中..."):
            for yv in y_vals:
                for xv in x_vals:
                    scan_rows.append(_run_one(xv, yv))
        scan_df = pd.DataFrame(scan_rows)
        st.session_state["scan_df"] = scan_df
        st.session_state["scan_meta"] = {
            "scan_var_x": scan_var_x, "scan_var_y": scan_var_y,
            "enable_2d": enable_2d, "fuel_material": fuel_material,
            "axis_ratio": ellipse_axis_ratio, "eccentricity_mm": eccentricity_mm,
            "threshold_mm": near_contact_threshold_mm,
        }

    if "scan_df" in st.session_state:
        scan_df = st.session_state["scan_df"]
        _sm = st.session_state.get("scan_meta", {})
        # 显示旧结果时全部用生成时的 meta 快照，避免被当前控件状态误解释
        _scan_enable_2d = _sm.get("enable_2d", enable_2d)
        _scan_var_x = _sm.get("scan_var_x", scan_var_x)
        _scan_var_y = _sm.get("scan_var_y", scan_var_y)
        _scan_threshold = _sm.get("threshold_mm", near_contact_threshold_mm)
        if _sm:
            st.caption(
                f"下表为上次运行扫描结果（x={_sm.get('scan_var_x')}, "
                f"y={_sm.get('scan_var_y')}, 材料={_sm.get('fuel_material')}, "
                f"a/b={_sm.get('axis_ratio')}, 偏心={_sm.get('eccentricity_mm')}mm）；"
                "修改参数后请重新点击运行扫描。")
        st.dataframe(scan_df.style.format({
            "x": "{:.4f}", "y": "{}", "min_gap_mm": "{:.4f}",
            "max_T_K": "{:.1f}", "max_stress_MPa": "{:.1f}"}), width="stretch")

        if _scan_enable_2d and HAS_PLOTLY and "y" in scan_df.columns:
            # min gap 连续热力图
            pivot = scan_df.pivot(index="y", columns="x", values="min_gap_mm")
            fig = go.Figure(data=go.Heatmap(
                z=pivot.values, x=pivot.columns, y=pivot.index,
                colorscale="RdYlGn", zmid=_scan_threshold,
                colorbar=dict(title="min gap / mm")))
            fig.update_layout(title=f"min gap 连续热力图 ({_scan_var_x} × {_scan_var_y})",
                              xaxis_title=_scan_var_x, yaxis_title=_scan_var_y, height=420)
            st.plotly_chart(fig, use_container_width=True)

            # status 离散分区热力图
            _status_code = {"open gap": 0, "near-contact": 1,
                            "initial contact / invalid": 2, "error": 3}
            scan_df["status_code"] = scan_df["status"].map(
                lambda s: _status_code.get(s, 3))
            pivot_s = scan_df.pivot(index="y", columns="x", values="status_code")
            fig_s = go.Figure(data=go.Heatmap(
                z=pivot_s.values, x=pivot_s.columns, y=pivot_s.index,
                colorscale=[[0, "#2e7d32"], [0.33, "#f9a825"],
                            [0.66, "#c62828"], [1, "#666"]],
                zmin=0, zmax=3, showscale=False,
                text=scan_df.pivot(index="y", columns="x", values="status").values,
                texttemplate="%{text}", textfont={"size": 8}))
            fig_s.update_layout(
                title=f"status 分区图（绿=open / 黄=near-contact / 红=invalid）",
                xaxis_title=_scan_var_x, yaxis_title=_scan_var_y, height=420)
            st.plotly_chart(fig_s, use_container_width=True)
        elif not _scan_enable_2d and HAS_PLOTLY:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=scan_df["x"], y=scan_df["min_gap_mm"],
                                     mode="lines+markers", name="min gap"))
            fig.add_hline(y=0, line_color="red")
            fig.add_hline(y=_scan_threshold, line_dash="dash", line_color="orange")
            fig.update_layout(title=f"min gap vs {_scan_var_x}", xaxis_title=_scan_var_x,
                              yaxis_title="min gap / mm", height=380)
            st.plotly_chart(fig, use_container_width=True)

        st.download_button("下载扫描结果 CSV",
                           scan_df.to_csv(index=False).encode("utf-8-sig"),
                           "parametric_scan.csv", "text/csv")

# ---- Tab 7: Multi-case compare ----
with tabs[7]:
    st.subheader("Multi-case compare 多工况对比")
    st.info("点击「钉住当前工况」保存当前参数组合，可叠加多个工况的周向曲线进行对比。")

    if "pinned_cases" not in st.session_state:
        st.session_state["pinned_cases"] = []

    pc1, pc2 = st.columns(2)
    case_label = st.text_input("工况标签",
                               value=f"{fuel_slug_shape[:4]}_ab{ellipse_axis_ratio:.2f}_e{eccentricity_mm:.3f}")
    if pc1.button("钉住当前工况", type="primary"):
        st.session_state["pinned_cases"].append({
            "label": case_label, "df": df_ecc.copy(),
            "min_gap": min_gap_mm, "max_T": max_center_temp_K, "status": main_status})
        st.success(f"已钉住: {case_label}")
    if pc2.button("清空所有钉住工况"):
        st.session_state["pinned_cases"] = []
        st.rerun()

    pinned = st.session_state["pinned_cases"]
    if pinned:
        summary_rows = [{"label": p["label"], "min_gap_mm": p["min_gap"],
                         "max_T_K": p["max_T"], "status": p["status"]} for p in pinned]
        st.dataframe(pd.DataFrame(summary_rows), width="stretch")

        if HAS_PLOTLY:
            metric_choice = st.radio("对比指标", ["gap_mm", "T_fuel_center_est_K",
                                                 "constrained_thermal_stress_MPa"], horizontal=True)
            fig = go.Figure()
            for p in pinned:
                fig.add_trace(go.Scatter(x=p["df"]["theta_deg"], y=p["df"][metric_choice],
                                         mode="lines", name=p["label"]))
            fig.update_layout(title=f"多工况对比: {metric_choice}", xaxis_title="θ / degree",
                              yaxis_title=metric_choice, height=450)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("尚未钉住任何工况。")

# ---- Tab 8: Burnup evolution ----
with tabs[8]:
    st.subheader("Burnup & swelling 燃耗演化（增强）")
    st.warning(
        "**Swelling-driven gap closure screening（筛查级，非燃耗性能预测）。** "
        "模型假设：各向同性肿胀、仅长轴方向半径增长消耗 min gap、不考虑包壳蠕变/燃料蠕变/"
        "接触压力反馈/钠状态变化/轴向变化。结果仅表示在给定简化 swelling 速率下，"
        "哪个燃耗量级可能使当前 min gap 被消耗，不代表预测闭合时点。")

    if fuel_material not in SWELLING_MODELS:
        st.warning(f"当前燃料 {fuel_material} 无内置 swelling 参数。金属燃料模型仅适用于 U-Zr 系。")
    else:
        burnup_range = [i * 0.5 for i in range(41)]
        bu_rows = []
        for bu in burnup_range:
            dv_solid = swelling_volume_fraction(fuel_material, bu, mode="solid")
            dv_total = swelling_volume_fraction(fuel_material, bu, mode="total")
            # gap closure 用总肿胀（保守）
            sw_a = swollen_radius(fuel_semi_major_mm, dv_total)
            sw_min_gap = min_gap_mm - (sw_a - fuel_semi_major_mm)
            bu_rows.append({"burnup_atpct": bu,
                            "solid_swelling_pct": dv_solid * 100,
                            "total_swelling_pct": dv_total * 100,
                            "swollen_a_mm": sw_a, "min_gap_after_swelling_mm": sw_min_gap})
        bu_df = pd.DataFrame(bu_rows)
        st.dataframe(bu_df.style.format({
            "burnup_atpct": "{:.1f}", "solid_swelling_pct": "{:.2f}",
            "total_swelling_pct": "{:.2f}",
            "swollen_a_mm": "{:.4f}", "min_gap_after_swelling_mm": "{:.4f}"}),
            width="stretch", height=300)
        st.caption("solid_swelling=固体裂变产物 1.5%/at.%（Matthews Eq.28）；"
                   "total_swelling=固体+气体工程经验值 3%/at.%，~30% 互连饱和（Hofman 1997）")

        c1, c2 = st.columns(2)
        closure = estimate_gap_closure_burnup(fuel_material, fuel_radius_mm, min_gap_mm, ellipse_axis_ratio)
        c1.metric("估算 gap closure 燃耗",
                  f"{closure:.2f} at.%" if not math.isnan(closure) else "N/A")
        c2.metric("当前 min gap", f"{min_gap_mm:.4f} mm")

        if HAS_PLOTLY:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=bu_df["burnup_atpct"], y=bu_df["min_gap_after_swelling_mm"],
                                     mode="lines", name="min gap after swelling"))
            fig.add_hline(y=0, line_color="red", annotation_text="contact")
            fig.add_hline(y=near_contact_threshold_mm, line_dash="dash", line_color="orange",
                          annotation_text="near-contact")
            fig.update_layout(title="Gap evolution vs burnup (swelling only)",
                              xaxis_title="burnup / at.%", yaxis_title="min gap / mm", height=420)
            st.plotly_chart(fig, use_container_width=True)

        st.download_button("下载燃耗演化 CSV",
                           bu_df.to_csv(index=False).encode("utf-8-sig"),
                           "burnup_evolution.csv", "text/csv")

# ---- Tab 9: Verification + Benchmark ----
with tabs[9]:
    st.subheader("Verification & Benchmark")
    st.info("Verification 检查数学自洽；Benchmark 框架用于后续填入实验数据做 validation。")

    vr = run_basic_verification(clad_inner_radius=clad_inner_radius,
                                smeared_density=smeared_density, eccentricity=eccentricity,
                                axis_ratio=ellipse_axis_ratio)
    if vr["all_passed"]:
        st.success("All basic verification checks passed.")
    else:
        st.warning("Some checks did not pass.")
    st.dataframe(pd.DataFrame(vr["checks"]), width="stretch")

    st.markdown("### Benchmark 框架（待填充实验数据）")
    st.caption("在此填入 EBR-II / FFTF 典型棒数据后，可自动对比计算值与实验值。")
    benchmark_df = pd.DataFrame([
        {"case": "EBR-II (待填入)", "metric": "gap closure burnup / at.%",
         "experimental": None, "FUEL-X": round(closure_burnup, 2) if not math.isnan(closure_burnup) else None,
         "source": "待从文献填入"},
        {"case": "EBR-II (待填入)", "metric": "max fuel center T / K",
         "experimental": None, "FUEL-X": round(max_center_temp_K, 1), "source": "待从文献填入"},
    ])
    st.dataframe(benchmark_df, width="stretch")
    st.warning("Benchmark 中的实验值为占位符，不代表真实数据。请从文献填入后再用于 validation。")

# ---- Tab 10: Report ----
with tabs[10]:
    st.subheader("HTML 分析报告导出")
    report_case_name = st.text_input("报告工况名",
                                     value=f"{fuel_material}_{fuel_slug_shape}_e{eccentricity_mm:.3f}")
    report_context = {
        "case_name": report_case_name,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "version": APP_VERSION,
        "main_status": main_status, "main_level": main_level,
        "fuel_material": fuel_material, "fuel_slug_shape": fuel_slug_shape,
        "axis_ratio": ellipse_axis_ratio, "smeared_density": smeared_density * 100,
        "clad_r": clad_inner_radius_mm, "ecc": eccentricity_mm,
        "bond_medium": bond_medium,
        "interpretation_lines": interpretation_lines,
        "key_metrics": {
            "最小 gap": f"{min_gap_mm:.4f} mm",
            "最高中心温度": f"{max_center_temp_K:.1f} K",
            "包壳外壁温度": f"{t_clad_outer:.1f} K",
            "有效包壳热导率": f"{_k_clad_eff:.2f} W/m/K",
            "中心温差（偏心）": f"{sum_ecc['tc_diff']:.2f} K",
            "热应力差值": f"{sum_ecc['stress_diff']:.2f} MPa",
            "Near-contact 阈值": f"{near_contact_threshold_mm:.4f} mm",
            "Zr 含量": (f"{zr_wt_pct:.1f} wt.%"
                       if fuel_material == "metallic U-Zr" else "N/A"),
            "蠕变应变率": (f"{creep_rate:.2e} /s"
                          if fuel_material == "metallic U-Zr" else "N/A"),
            "1%蠕变应变时间": (f"{creep_relax_hours:.1f} h"
                             if fuel_material == "metallic U-Zr"
                             and creep_relax_hours < 1e9 else "N/A"),
            "蠕变相区": (creep_phase if fuel_material == "metallic U-Zr" else "N/A"),
            "蠕变孔隙率": (f"{porosity_for_creep:.2f}"
                          if fuel_material == "metallic U-Zr" else "N/A"),
            "目标燃耗": (f"{target_burnup_atpct:.1f} at.%" if enable_burnup else "N/A"),
            "肿胀 ΔV/V": (f"{swelling_dv*100:.1f}%" if enable_burnup else "N/A"),
            "肿胀后 min gap": (f"{swollen_min_gap_mm:.4f} mm"
                              if enable_burnup else "N/A"),
        },
    }
    if st.button("预览报告", type="primary"):
        html = generate_html_report(report_context)
        st.session_state["report_html"] = html
        components.html(html, height=600, scrolling=True)
    if "report_html" in st.session_state:
        st.download_button(
            "下载 HTML 报告",
            st.session_state["report_html"].encode("utf-8"),
            file_name=f"FUEL-X_report_{report_case_name.replace(' ', '_')}.html",
            mime="text/html")

# ---- Tab 11: Data ----
with tabs[11]:
    st.subheader("Data 数据下载")
    export_case_name = st.text_input(
        "Case name",
        value=f"{fuel_material} {fuel_slug_shape} SD{smeared_density*100:.1f} ecc{eccentricity_mm:.3f}")
    current_case_data = {
        "case_name": export_case_name,
        "description": (
            f"FUEL-X enhanced case | status={main_status}, "
            f"min_gap={min_gap_mm:.4f} mm, {fuel_material}, {bond_medium}."),
        "parameters": {
            "fuel_material": fuel_material,
            "clad_inner_radius_mm": float(clad_inner_radius_mm),
            "geometry_mode": geometry_mode,
            "equivalent_fuel_radius_mm": float(fuel_radius_mm),
            "target_smeared_density_percent": (
                float(target_smeared_density_percent)
                if target_smeared_density_percent is not None else None),
            "fuel_slug_shape": fuel_slug_shape,
            "ellipse_axis_ratio": float(ellipse_axis_ratio),
            "eccentricity_mm": float(eccentricity_mm),
            "near_contact_threshold_mm": float(near_contact_threshold_mm),
            "bond_medium": bond_medium,
            "conductance_model": conductance_model,
            "jump_distance_mm": float(jump_distance_mm),
            "roughness_correction_mm": float(roughness_correction_mm),
            "k_gap": float(k_gap), "k_fuel": float(k_fuel),
            "q_flux": float(q_flux), "t_clad_inner": float(t_clad_inner),
            "alpha_fuel": float(alpha_fuel), "E_fuel_GPa": float(e_fuel_gpa),
            "nu_fuel": float(nu_fuel), "t_ref": float(t_ref), "n_theta": int(n_theta),
            # 增强版参数
            "use_temp_dependent_k": bool(use_temp_dependent_k),
            "clad_material_name": clad_material_name,
            "clad_thickness_mm": float(clad_thickness_mm),
            "k_clad": float(k_clad),
            "k_clad_effective_W_m_K": float(_k_clad_eff),
            "enable_burnup": bool(enable_burnup),
            "target_burnup_atpct": float(target_burnup_atpct),
            "zr_wt_pct": float(zr_wt_pct),
            "porosity_for_creep": float(porosity_for_creep),
        },
        "metadata": {"created_by": "FUEL-X Enhanced", "software_version": APP_VERSION,
                     "main_status": main_status, "min_gap_mm": float(min_gap_mm)},
    }
    case_json = json.dumps(current_case_data, ensure_ascii=False, indent=2)
    st.download_button("Download case JSON", case_json.encode("utf-8"),
                       export_case_name.replace(" ", "_") + ".json", "application/json")

    st.markdown("**周向结果**")
    st.dataframe(df_all, width="stretch")
    st.download_button("下载周向结果 CSV", df_all.to_csv(index=False).encode("utf-8-sig"),
                       "fuel_x_profile_results.csv", "text/csv")
    st.download_button("下载敏感性 CSV", sens_df.to_csv(index=False).encode("utf-8-sig"),
                       "fuel_x_sensitivity.csv", "text/csv")
    st.download_button("下载 shape comparison CSV",
                       comparison_df.to_csv(index=False).encode("utf-8-sig"),
                       "fuel_x_shape_comparison.csv", "text/csv")




