import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
import numpy as np
from scipy import signal

# -----------------------------------------------------------------------------
# 1. 网页配置
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Medical Data Pro v87.0", layout="wide", page_icon="💊")

st.markdown("""
<style>
    .stApp { background-color: #F5F5F7; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
    section[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E5E5EA; }
    div[data-testid="metric-container"] { background-color: #FFFFFF; padding: 20px; border-radius: 16px; box-shadow: 0 4px 12px rgba(0,0,0,0.03); }
    .stExpander { background-color: #FFFFFF; border-radius: 16px !important; border: none !important; box-shadow: 0 2px 8px rgba(0,0,0,0.02); }
    .success-box { padding:12px; background-color:#EBFBF3; border-radius:12px; color:#34C759; border: 1px solid #34C75920; margin-bottom:10px; }
</style>
""", unsafe_allow_html=True)

st.title("💊 Medical Data Pro (v87.0 智能过滤版)")
st.caption("v87.0 | **剔除虚假最佳血压 (样本加权)** | 修复滞后伪影 | 全能分析")

# -----------------------------------------------------------------------------
# 2. 核心数据处理
# -----------------------------------------------------------------------------
@st.cache_data
def robust_read_file(file):
    try:
        file.seek(0)
        df = pd.read_excel(file, na_values=['\\N', 'NaN', 'nan', ''])
        return df
    except: pass
    encodings = ['utf-8', 'gbk', 'gb18030']
    for enc in encodings:
        try:
            file.seek(0)
            df = pd.read_csv(file, encoding=enc, na_values=['\\N', 'NaN', 'nan', ''])
            return df
        except: pass
    return None

def detect_columns(df):
    time_col = None
    candidates = [c for c in df.columns if any(k in str(c).lower() for k in ['start_time', 'record_time', 'time'])]
    if candidates:
        candidates = [c for c in candidates if 'stop' not in str(c).lower() and 'end' not in str(c).lower()]
        if candidates: time_col = candidates[0]
    if not time_col:
        for col in df.columns:
            if any(k in str(col).lower() for k in ['date', '记录时间', '时间', '开始', 'start', 't']): time_col = col; break
    event_col = None
    evt_candidates = [c for c in df.columns if any(k in str(c).lower() for k in ['event_name', 'event_desc'])]
    if evt_candidates: event_col = evt_candidates[0]
    if not event_col:
        for col in df.columns:
            if 'id' in str(col).lower(): continue
            if any(k in str(col).lower() for k in ['event', 'name', 'desc', '事件', '标记']): event_col = col; break
    return time_col, event_col

def detect_drug_columns(df):
    name_col, start_col, end_col = None, None, None
    for c in df.columns:
        c_lower = str(c).lower()
        if '药' in c_lower or 'drug' in c_lower or 'name' in c_lower: name_col = c
        if '开始' in c_lower or 'start' in c_lower: start_col = c
        if '结束' in c_lower or 'end' in c_lower or 'stop' in c_lower: end_col = c
    return name_col, start_col, end_col

def normalize_to_time_only(series):
    try:
        clean_s = series.astype(str).str.strip()
        dt = pd.to_datetime(clean_s, errors='coerce')
        base = pd.Timestamp("2000-01-01")
        return base + (dt - dt.dt.normalize())
    except: return None

def process_vital_files(file_list, mode):
    all_dfs = []
    for file in file_list:
        df = robust_read_file(file)
        if df is not None:
            df.columns = df.columns.astype(str).str.strip()
            all_dfs.append(df)
    if not all_dfs: return None, None, "Unknown", "读取失败"

    final_df = None
    final_time_col = None
    reference_date_str = "Unknown"
    
    for df in all_dfs:
        t_col, _ = detect_columns(df)
        if t_col:
            try:
                temp = pd.to_datetime(df[t_col].astype(str).str.strip(), errors='coerce')
                valid = temp[temp.dt.year > 1900]
                if not valid.empty: reference_date_str = valid.dt.date.mode()[0].strftime('%Y-%m-%d'); break
            except: pass

    try:
        processed_dfs = []
        for df in all_dfs:
            t_col, _ = detect_columns(df)
            if t_col:
                df[t_col] = normalize_to_time_only(df[t_col])
                if mode == "横向合并 (Cols)": df = df.dropna(subset=[t_col]).drop_duplicates(subset=[t_col]).set_index(t_col)
                processed_dfs.append(df)
        if mode == "纵向拼接 (Time)":
            final_df = pd.concat(processed_dfs, ignore_index=True)
            t_col_final, _ = detect_columns(final_df)
            if t_col_final: final_df = final_df.dropna(subset=[t_col_final]).sort_values(t_col_final); final_time_col = t_col_final
        else:
            final_df = processed_dfs[0].join(processed_dfs[1:], how='outer').reset_index()
            final_df.columns.values[0] = 'Time'
            final_time_col = 'Time'
            final_df = final_df.sort_values(final_time_col)
            final_df = final_df.loc[:, ~final_df.columns.duplicated()]
            
    except Exception as e: return None, None, "Unknown", str(e)
    return final_df, final_time_col, reference_date_str, None

def clean_vital_data(series, metric_name):
    name = str(metric_name).upper()
    clean_s = series.copy()
    min_val, max_val = None, None
    if any(x in name for x in ['BP', 'MAP', 'SYS', 'DIA', 'ART', 'ABP']): min_val, max_val = 40, 200
    elif any(x in name for x in ['HEART', 'HR', 'PULSE', 'RATE', 'PR']) and 'RESP' not in name: min_val, max_val = 50, 180
    elif any(x in name for x in ['STO2', 'SPO2', 'SAT', 'O2']): min_val, max_val = 60, 90
    elif any(x in name for x in ['VR', 'VRX', 'COX', 'IC']): min_val, max_val = -1.0, 1.0
    if min_val is not None:
        mask = (clean_s < min_val) | (clean_s > max_val)
        clean_s[mask] = np.nan
        clean_s = clean_s.interpolate(method='linear', limit=10)
    return clean_s

def get_smart_color(metric_name, left_color, right_color):
    name = str(metric_name).upper()
    if any(x in name for x in ['BP', 'PRESS', 'MAP', 'SYS', 'DIA', '血压', 'ART', 'ABP']): return "#FF3B30"
    is_left = bool(re.search(r'\bL\d|\bLEFT|L-|L_', name))
    is_right = bool(re.search(r'\bR\d|\bRIGHT|R-|R_', name))
    if is_left: return left_color
    if is_right: return right_color
    return "#86868B"

# -----------------------------------------------------------------------------
# 4. 界面逻辑
# -----------------------------------------------------------------------------
app_mode = st.radio("📱 模式", ["📉 波形监测 (Viewer)", "🔬 深度分析 (Analysis)"], horizontal=True, label_visibility="collapsed")
st.markdown("---")

with st.sidebar.expander("📂 1. 数据源", expanded=True):
    uploaded_files = st.file_uploader("体征数据", type=['csv', 'xlsx', 'xls'], accept_multiple_files=True)
    merge_mode = st.radio("模式", ("纵向拼接 (Time)", "横向合并 (Cols)"), index=1)

df_vital = None
time_col = None
vital_ref_date_str = "Unknown" 

if uploaded_files:
    res = process_vital_files(uploaded_files, merge_mode)
    if len(res) == 4: df_vital, time_col, vital_ref_date_str, err = res
    else: df_vital, time_col, err = None, None, res[3] if len(res)>3 else "Format Error"
    if err: st.error(f"❌ {err}")

# 事件管理
final_event_df = None
with st.sidebar.expander("📌 2. 事件流", expanded=True):
    event_file = st.file_uploader("事件表 (可选)", type=['csv', 'xlsx', 'xls'])
    if event_file:
        raw_event = robust_read_file(event_file)
        if raw_event is not None:
            raw_event.columns = raw_event.columns.astype(str).str.strip()
            t_col_raw, n_col = detect_columns(raw_event)
            if n_col and t_col_raw:
                st.markdown(f"<div class='success-box'>✅ 已识别: {n_col}</div>", unsafe_allow_html=True)
                clean_df = raw_event[[n_col, t_col_raw]].dropna().copy()
                clean_df[t_col_raw] = normalize_to_time_only(clean_df[t_col_raw])
                clean_df.columns = ['事件名称', '原始时间']
                clean_df['偏移(秒)'] = 0
                edited_df = st.data_editor(clean_df, hide_index=True, num_rows="fixed", height=150)
                final_event_df = edited_df.copy()
                final_event_df['Time'] = pd.to_datetime(final_event_df['原始时间']) + pd.to_timedelta(final_event_df['偏移(秒)'], unit='s')
                final_event_df.rename(columns={'事件名称': 'Event'}, inplace=True)
                final_event_df = final_event_df.sort_values('Time')
            else: st.error("❌ 无法识别表头")

# 药物管理
final_drug_df = None
with st.sidebar.expander("💊 3. 药物记录 (智能识别)", expanded=True):
    drug_file = st.file_uploader("药物表 (可选)", type=['csv', 'xlsx', 'xls'])
    if drug_file:
        raw_drug = robust_read_file(drug_file)
        if raw_drug is not None:
            raw_drug.columns = raw_drug.columns.astype(str).str.strip()
            d_name, d_start, d_end = detect_drug_columns(raw_drug)
            if d_name and d_start:
                st.markdown(f"<div class='success-box'>✅ 已识别: {d_name}</div>", unsafe_allow_html=True)
                raw_drug[d_start] = normalize_to_time_only(raw_drug[d_start])
                if d_end: raw_drug[d_end] = normalize_to_time_only(raw_drug[d_end])
                final_drug_df = raw_drug.copy()
                final_drug_df['Internal_Plot_Name'] = final_drug_df[d_name]
                final_drug_df['Internal_Plot_Start'] = final_drug_df[d_start]
                final_drug_df['Internal_Plot_End'] = final_drug_df[d_end] if d_end else pd.NaT
            else: st.error("❌ 未找到药物列")

# 手动标记
with st.sidebar.expander("✏️ 4. 手动标记", expanded=False):
    c1, c2 = st.columns(2)
    manual_time_str = c1.text_input("Time", value="10:00:00")
    manual_name = c2.text_input("Event", value="Mark")
    if 'manual_events' not in st.session_state: st.session_state['manual_events'] = []
    if st.button("➕ Add"):
        try:
            t_obj = pd.to_datetime(f"2000-01-01 {manual_time_str}")
            st.session_state['manual_events'].append({'Time': t_obj, 'Event': manual_name})
        except: pass
    if st.session_state['manual_events']:
        if st.button("🗑️ Clear"): st.session_state['manual_events'] = []

if st.session_state['manual_events']:
    manual_df = pd.DataFrame(st.session_state['manual_events'])
    if final_event_df is not None: final_event_df = pd.concat([final_event_df, manual_df], ignore_index=True)
    else: final_event_df = manual_df
if final_event_df is not None: final_event_df = final_event_df.sort_values('Time')


# =============================================================================
# 模式 A: 波形监测 (Viewer)
# =============================================================================
if app_mode == "📉 波形监测 (Viewer)":
    if df_vital is not None:
        num_cols = df_vital.select_dtypes(include=['number']).columns
        valid_cols = [c for c in num_cols if df_vital[c].count() > 0]

        c1, c2, c3, c4 = st.columns(4)
        with c1: st.metric("📊 Points", f"{df_vital.shape[0]}")
        with c2: 
            dur = (df_vital[time_col].max() - df_vital[time_col].min()).total_seconds() / 60
            st.metric("🕒 Duration", f"{dur:.1f} min")
        with c3: st.metric("📌 Events", f"{len(final_event_df)}" if final_event_df is not None else "0")
        with c4: st.metric("💊 Drugs", f"{len(final_drug_df)}" if final_drug_df is not None else "0")
        st.markdown("---")

        layout_mode = st.sidebar.radio("排版模式", ["标准四行 (BP/BVI/VRx/StO2)", "自由定制"], index=0)
        
        chart_configs = []
        all_selected_metrics = []
        x_axis = list(df_vital.columns).index(time_col)
        x_col_name = df_vital.columns[x_axis]

        if layout_mode == "自由定制":
            num_charts = st.sidebar.number_input("Charts", 1, 10, 1)
            for i in range(int(num_charts)):
                st.sidebar.markdown(f"**Chart {i+1}**")
                title = st.sidebar.text_input(f"Title {i+1}", key=f"t{i}")
                metrics = st.sidebar.multiselect(f"Metrics {i+1}", valid_cols, key=f"m{i}")
                chart_configs.append({"title": title, "metrics": metrics})
                for m in metrics: all_selected_metrics.append(m)
        else:
            row1 = [c for c in valid_cols if any(k in c.upper() for k in ['MAP','SBP','BP']) and 'STO2' not in c.upper()]
            row2 = [c for c in valid_cols if 'BVI' in c.upper()]
            row3 = [c for c in valid_cols if any(k in c.upper() for k in ['VR','VRX'])]
            row4 = [c for c in valid_cols if 'STO2' in c.upper()]
            if row1: chart_configs.append({"title": "Blood Pressure (BP/MAP)", "metrics": row1})
            if row2: chart_configs.append({"title": "BVI (Blood Volume Index)", "metrics": row2})
            if row3: chart_configs.append({"title": "VRx (Autoregulation Index)", "metrics": row3})
            if row4: chart_configs.append({"title": "StO2 (Cerebral Oxygenation)", "metrics": row4})
            for cfg in chart_configs:
                for m in cfg['metrics']: all_selected_metrics.append(m)

        with st.sidebar.expander("🎨 视觉设置", expanded=True):
            clean_enable = st.checkbox("🧹 智能清洗", value=True)
            smooth_win = st.slider("🌊 平滑", 0, 60, 0)
            st.markdown("---")
            axis_font_size = st.slider("🔠 坐标轴字号", 10, 30, 30)
            legend_font_size = st.slider("🔠 图例字号", 12, 30, 30)
            st.markdown("---")
            theme_options = {"Apple Blue / Orange": ("#007AFF", "#FF9500"), "Teal / Purple": ("#30B0C7", "#AF52DE")}
            selected_theme = st.selectbox("配色", list(theme_options.keys()))
            left_color, right_color = theme_options[selected_theme]
            
            custom_colors = {}
            if all_selected_metrics:
                for m in all_selected_metrics: custom_colors[m] = get_smart_color(m, left_color, right_color)

            st.markdown("---")
            auto_scale_r1 = st.checkbox("Auto BP", True)
            y1_range = None if auto_scale_r1 else [st.number_input("BP Min", 0.0), st.number_input("BP Max", 200.0)]
            auto_scale_r2 = st.checkbox("Auto BVI", True)
            y2_range = None if auto_scale_r2 else [st.number_input("BVI Min", -10.0), st.number_input("BVI Max", 10.0)]
            auto_scale_r3 = st.checkbox("Auto VRx", True)
            y3_range = None if auto_scale_r3 else [st.number_input("VRx Min", 0.0), st.number_input("VRx Max", 1.0)]
            auto_scale_r4 = st.checkbox("Auto StO2", True)
            y4_range = None if auto_scale_r4 else [st.number_input("StO2 Min", 0.0), st.number_input("StO2 Max", 100.0)]
            
            st.markdown("---")
            annotation_font_size = st.slider("事件字体", 8, 24, 24)
            text_collision_gap = st.slider("避让间距", 30, 600, 120)

        with st.sidebar.expander("📏 参考线", expanded=True):
            ref_enable = st.checkbox("启用", True)
            c1, c2 = st.columns(2)
            ref_kw = c1.text_input("关键词", "VR")
            ref_val = c2.number_input("数值", 0.3)
            line_dash_map = {"dash": "dash", "dot": "dot", "solid": "solid"}
            ref_style = st.selectbox("Style", list(line_dash_map.keys()))

        if chart_configs:
            vital_base_h = 300
            total_vital_h = len(chart_configs) * vital_base_h
            drug_pixel_h = 0
            has_drugs = (final_drug_df is not None)
            unique_drugs = []
            
            if has_drugs:
                unique_drugs = final_drug_df['Internal_Plot_Name'].unique().tolist()
                drug_pixel_h = max(150, len(unique_drugs) * 40 + 60)
            
            total_fig_height = total_vital_h + drug_pixel_h
            row_heights = []
            for _ in range(len(chart_configs)):
                row_heights.append(vital_base_h / total_fig_height)
            if has_drugs:
                row_heights.append(drug_pixel_h / total_fig_height)
            
            total_rows = len(chart_configs) + (1 if has_drugs else 0)

            fig = make_subplots(
                rows=total_rows, cols=1, 
                shared_xaxes=True,           
                vertical_spacing=0.02, 
                subplot_titles=[c['title'] for c in chart_configs] + (["药物甘特图"] if has_drugs else []),
                row_heights=row_heights,    
                specs=[[{"secondary_y": True}]] * len(chart_configs) + ([[{"secondary_y": False}]] if has_drugs else [])
            )
            
            fig.update_annotations(font=dict(size=axis_font_size + 2)) 
            
            for i, config in enumerate(chart_configs):
                row_idx = i + 1
                legend_group = "legend" if row_idx == 1 else f"legend{row_idx}"
                
                for metric in config['metrics']:
                    line_color = custom_colors.get(metric, '#333')
                    plot_data = df_vital[metric]
                    if clean_enable: plot_data = clean_vital_data(plot_data, metric)
                    if smooth_win > 0: plot_data = plot_data.rolling(window=smooth_win, center=True).mean()
                    
                    fig.add_trace(go.Scatter(x=df_vital[x_col_name], y=plot_data, name=metric, mode='lines', line=dict(width=2, color=line_color), legend=legend_group), row=row_idx, col=1, secondary_y=False)
                
                if ref_enable and any(ref_kw.upper() in m.upper() for m in config['metrics']):
                    fig.add_hline(y=ref_val, line_dash=line_dash_map[ref_style], line_color="#FF3B30", row=row_idx, col=1)

                if layout_mode.startswith("Standard"):
                    if "Blood" in config['title']:
                        if not auto_scale_r1 and y1_range: fig.update_yaxes(range=y1_range, row=row_idx, col=1)
                    elif "BVI" in config['title']:
                        if not auto_scale_r2 and y2_range: fig.update_yaxes(range=y2_range, row=row_idx, col=1)
                    elif "VRx" in config['title']:
                        if not auto_scale_r3 and y3_range: fig.update_yaxes(range=y3_range, row=row_idx, col=1)
                    elif "StO2" in config['title']:
                        if not auto_scale_r4 and y4_range: fig.update_yaxes(range=y4_range, row=row_idx, col=1)
                else:
                    fig.update_yaxes(autorange=True, row=row_idx, col=1)

            view_events = pd.DataFrame()
            if final_event_df is not None:
                x_min = df_vital[x_col_name].min()
                x_max = df_vital[x_col_name].max()
                view_events = final_event_df[(final_event_df['Time'] >= x_min - pd.Timedelta(hours=4)) & (final_event_df['Time'] <= x_max + pd.Timedelta(hours=4))].copy().sort_values('Time')
                
                num_levels = 15; base_h = 1.05; step_h = 0.03 + (annotation_font_size - 10) * 0.0015
                level_heights = [base_h + i * step_h for i in range(num_levels)]
                last_evt = [None] * num_levels
                gap = pd.Timedelta(seconds=text_collision_gap)

                for idx, row in enumerate(view_events.itertuples()):
                    for r in range(1, len(chart_configs) + 1):
                        fig.add_vline(x=row.Time, line_dash="dot", line_color="#C7C7CC", line_width=1, opacity=0.6, row=r, col=1)
                    
                    chosen_level = 0
                    for lvl in range(num_levels):
                        if last_evt[lvl] is None or (row.Time - last_evt[lvl]) > gap: chosen_level = lvl; break
                        if lvl == num_levels - 1: chosen_level = idx % num_levels
                    last_evt[chosen_level] = row.Time
                    y_pos = level_heights[chosen_level]
                    fig.add_annotation(x=row.Time, y=y_pos, xref="x", yref="paper", text=f"{row.Event}", showarrow=True, arrowhead=0, arrowwidth=1, ax=0, ay=15, bgcolor="rgba(255,255,255,0.9)")

            if has_drugs:
                drug_row_idx = total_rows
                drug_y_map = {name: i for i, name in enumerate(unique_drugs)}
                for idx, row in enumerate(final_drug_df.itertuples()):
                    y_pos = drug_y_map[row.Internal_Plot_Name]
                    if pd.notnull(row.Internal_Plot_End):
                        fig.add_trace(go.Scatter(x=[row.Internal_Plot_Start, row.Internal_Plot_End], y=[y_pos, y_pos], mode="lines", line=dict(color="#34C759", width=12), showlegend=False, hoverinfo="text", text=f"{row.Internal_Plot_Name}"), row=drug_row_idx, col=1)
                    else:
                        fig.add_trace(go.Scatter(x=[row.Internal_Plot_Start], y=[y_pos], mode="markers", marker=dict(symbol="diamond", size=12, color="#AF52DE"), showlegend=False, hoverinfo="text", text=f"{row.Internal_Plot_Name}"), row=drug_row_idx, col=1)
                
                fig.update_yaxes(tickvals=list(range(len(unique_drugs))), ticktext=unique_drugs, row=drug_row_idx, col=1, tickfont=dict(size=axis_font_size))

            if not view_events.empty:
                u_min = min(x_min, view_events['Time'].min()) - pd.Timedelta(minutes=5)
                u_max = max(x_max, view_events['Time'].max()) + pd.Timedelta(minutes=5)
                fig.update_xaxes(range=[u_min, u_max], tickformat="%H:%M:%S")

            legend_style = dict(x=1.01, xanchor="left", yanchor="top", font=dict(size=legend_font_size), bgcolor="rgba(255,255,255,0.8)", bordercolor="#ccc", borderwidth=1)
            layout_args = dict(
                height=total_fig_height,
                hovermode="x unified",
                margin=dict(t=150, r=250, l=30, b=50),
                plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                font=dict(size=axis_font_size),
                legend=dict(**legend_style, y=1.00) 
            )
            plot_ratios = row_heights
            accumulated_height = 0
            for r in range(2, len(chart_configs) + 1):
                prev_ratio = plot_ratios[r-2]
                accumulated_height += prev_ratio + 0.02 
                y_pos = 1.0 - accumulated_height
                layout_args[f"legend{r}"] = dict(**legend_style, y=max(0, y_pos))

            fig.update_layout(**layout_args)
            fig.update_xaxes(showgrid=True, gridcolor='#F2F2F7', showline=True, linewidth=1, linecolor='#E5E5EA', mirror=True, tickformat="%H:%M:%S", tickfont=dict(size=axis_font_size))
            fig.update_yaxes(showgrid=True, gridcolor='#F2F2F7', showline=True, linewidth=1, linecolor='#E5E5EA', mirror=True, tickfont=dict(size=axis_font_size))
            
            st.plotly_chart(fig, use_container_width=True)

        if final_drug_df is not None:
            with st.expander("查看药物原始表格"):
                display_df = final_drug_df.drop(columns=['Internal_Plot_Name', 'Internal_Plot_Start', 'Internal_Plot_End'], errors='ignore')
                st.dataframe(display_df, use_container_width=True)

# =============================================================================
# MODE B: Analysis
# =============================================================================
elif app_mode == "🔬 深度分析 (Analysis)":
    if df_vital is None: st.info("👈 请先在左侧上传数据")
    else:
        num_cols = df_vital.select_dtypes(include=['number']).columns
        valid_cols = [c for c in num_cols if df_vital[c].count() > 0]
        
        st.subheader("📋 自动生成病历摘要")
        report_text = f"【监测报告】\n监测日期: {vital_ref_date_str}\n" 
        report_text += f"监测时长: {(df_vital[time_col].max() - df_vital[time_col].min()).total_seconds()/60:.1f} 分钟\n"
        
        vrx_cols = [c for c in df_vital.columns if any(k in c.upper() for k in ['VR', 'VRX', 'COX', 'IC'])]
        if vrx_cols:
            st.markdown("### 🧠 自动调节负荷分析 (VRx > 0.3)")
            cols_ui = st.columns(len(vrx_cols))
            report_text += "\n【脑血管自动调节 (Autoregulation) 负荷分析】\n"
            report_text += "阈值设定: VRx > 0.3 (指示自动调节受损)\n"
            for idx, col in enumerate(vrx_cols):
                clean_s = clean_vital_data(df_vital[col], col).dropna()
                if len(clean_s) > 0:
                    ratio = (clean_s > 0.3).mean()
                    val_str = f"{ratio:.1%}"
                    cols_ui[idx].metric(
                        label=f"{col} Burden", 
                        value=val_str, 
                        delta="⚠️ High Risk" if ratio > 0.5 else "Stable",
                        delta_color="inverse"
                    )
                    report_text += f"- {col}: {val_str} 的时间处于受损区间 (>0.3)\n"
        
        if final_event_df is not None and not final_event_df.empty:
            report_text += "\n【主要事件流程】\n"
            for idx, row in final_event_df.iterrows():
                report_text += f"{row['Time'].strftime('%H:%M:%S')} - {row['Event']}\n"
        
        with st.expander("查看完整文本报告", expanded=False):
            st.text_area("报告文本", report_text, height=200)

        st.markdown("---")
        
        st.subheader("🔍 高级探索分析")
        tab1, tab2, tab3, tab4 = st.tabs(["📊 多参数热力图", "🩸 最佳血压 (MAPopt)", "⚡ 事件堆叠分析", "📉 滞后性分析"])
        
        with tab1:
            st.markdown("**发现不同体征之间的正负相关性 (Pearson Correlation)**")
            if len(valid_cols) > 1:
                corr_matrix = df_vital[valid_cols].corr()
                fig_corr = go.Figure(data=go.Heatmap(
                    z=corr_matrix.values,
                    x=corr_matrix.columns,
                    y=corr_matrix.index,
                    colorscale='RdBu_r', zmin=-1, zmax=1,
                    hoverongaps=False
                ))
                fig_corr.update_layout(height=600, width=800, title="Correlation Matrix")
                st.plotly_chart(fig_corr)
            else:
                st.info("数据列不足，无法计算相关性。")

        with tab2:
            st.markdown("**寻找脑血管调节能力最强时的血压值 (Minimum VRx)**")
            c1, c2 = st.columns(2)
            map_cand = [c for c in valid_cols if any(k in c.upper() for k in ['MAP', 'ABP', 'BP'])]
            vr_cand = [c for c in valid_cols if any(k in c.upper() for k in ['VR', 'VRX', 'COX'])]
            
            sel_map = c1.selectbox("选择 MAP (血压)", map_cand, index=0 if map_cand else 0) if map_cand else None
            sel_vr = c2.selectbox("选择 VRx (调节指数)", vr_cand, index=0 if vr_cand else 0) if vr_cand else None
            
            if sel_map and sel_vr:
                bin_step = st.slider("血压分段步长 (mmHg)", 2, 10, 5)
                # ✨✨✨ 关键修改：过滤非生理性的低血压数据 (MAP < 60) ✨✨✨
                temp_df = df_vital[[sel_map, sel_vr]].dropna()
                temp_df = temp_df[(temp_df[sel_map] > 60) & (temp_df[sel_map] < 180)] 
                
                if not temp_df.empty:
                    bins = range(int(temp_df[sel_map].min()), int(temp_df[sel_map].max()) + bin_step, bin_step)
                    temp_df['MAP_Bin'] = pd.cut(temp_df[sel_map], bins=bins)
                    
                    # ✨✨✨ 关键修改：计算样本量，并过滤样本过少的 Bin ✨✨✨
                    grouped = temp_df.groupby('MAP_Bin', observed=True)[sel_vr].agg(['mean', 'count']).reset_index()
                    grouped['MAP_Center'] = grouped['MAP_Bin'].apply(lambda x: x.mid).astype(float)
                    
                    # 过滤: 只有当该血压段的数据点超过总数据的 1% 时才认为有效
                    total_count = len(temp_df)
                    grouped = grouped[grouped['count'] > (total_count * 0.01)]
                    
                    if not grouped.empty:
                        min_row = grouped.loc[grouped['mean'].idxmin()]
                        
                        fig_opt = go.Figure()
                        fig_opt.add_trace(go.Scatter(x=grouped['MAP_Center'], y=grouped['mean'], mode='lines+markers', name='VRx Curve', line_shape='spline'))
                        fig_opt.add_trace(go.Scatter(x=[min_row['MAP_Center']], y=[min_row['mean']], mode='markers', marker=dict(color='red', size=15), name=f'Optimal MAP: {min_row["MAP_Center"]:.0f}'))
                        
                        st.success(f"🩺 建议最佳血压 (Optimal MAP) 约为: **{min_row['MAP_Center']:.0f} mmHg**")
                        fig_opt.update_layout(xaxis_title="MAP (mmHg)", yaxis_title=f"Mean {sel_vr}", hovermode="x unified")
                        st.plotly_chart(fig_opt)
                    else:
                        st.warning("有效数据分布过于分散，无法计算最佳曲线。")
                else:
                    st.warning("过滤后无有效数据 (可能是 MAP 数值过低)。")

        with tab3:
            st.markdown("**评估特定事件（如给药）前后的数据变化趋势**")
            if final_event_df is not None and not final_event_df.empty:
                unique_events = final_event_df['Event'].unique()
                target_event = st.selectbox("选择要分析的事件", unique_events)
                target_metric = st.selectbox("选择观察指标", valid_cols)
                window_min = st.slider("分析窗口 (分钟)", 1, 15, 5)
                
                event_times = final_event_df[final_event_df['Event'] == target_event]['Time']
                
                segments = []
                for t in event_times:
                    start_t = t - pd.Timedelta(minutes=window_min)
                    end_t = t + pd.Timedelta(minutes=window_min)
                    seg = df_vital[(df_vital[time_col] >= start_t) & (df_vital[time_col] <= end_t)][[time_col, target_metric]].copy()
                    if not seg.empty:
                        seg['RelTime'] = (seg[time_col] - t).dt.total_seconds()
                        seg = seg.set_index('RelTime')
                        seg = seg.reindex(range(-window_min*60, window_min*60 + 1, 10), method='nearest')
                        seg.index.name = 'RelTime' 
                        seg = seg.reset_index()
                        segments.append(seg)
                
                if segments:
                    all_segs = pd.concat(segments)
                    avg_trend = all_segs.groupby('RelTime')[target_metric].mean().reset_index() 
                    
                    fig_evt = go.Figure()
                    fig_evt.add_trace(go.Scatter(x=avg_trend['RelTime']/60, y=avg_trend[target_metric], mode='lines', name='Average Trend'))
                    fig_evt.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="Event Occurred")
                    fig_evt.update_layout(xaxis_title="Relative Time (min)", yaxis_title=target_metric)
                    st.plotly_chart(fig_evt)
                    st.caption(f"基于 {len(segments)} 次 '{target_event}' 事件的平均趋势")
                else:
                    st.warning("所选事件范围内无有效数据。")
            else:
                st.info("请先在侧边栏上传或标记事件。")

        with tab4:
            st.markdown("**计算两个体征之间的时间延迟 (Cross-Correlation)**")
            lc1, lc2 = st.columns(2)
            sig1 = lc1.selectbox("信号 1 (参考)", valid_cols, index=0)
            sig2 = lc2.selectbox("信号 2 (滞后)", valid_cols, index=1 if len(valid_cols)>1 else 0)
            
            if st.button("计算滞后时间"):
                s1 = df_vital[sig1].interpolate().fillna(method='bfill').fillna(method='ffill')
                s2 = df_vital[sig2].interpolate().fillna(method='bfill').fillna(method='ffill')
                
                s1 = signal.detrend(s1)
                s2 = signal.detrend(s2)
                
                corr = signal.correlate(s1, s2, mode='same') / np.sqrt(signal.correlate(s1, s1, mode='same')[int(len(s1)/2)] * signal.correlate(s2, s2, mode='same')[int(len(s2)/2)])
                lags = signal.correlation_lags(len(s1), len(s2), mode='same')
                
                avg_dt = (df_vital[time_col].iloc[-1] - df_vital[time_col].iloc[0]).total_seconds() / len(df_vital)
                
                valid_indices = np.where((lags * avg_dt > -180) & (lags * avg_dt < 180))[0]
                
                if len(valid_indices) > 0:
                    local_corr = corr[valid_indices]
                    local_lags = lags[valid_indices]
                    lag_idx = np.argmax(local_corr)
                    time_lag = local_lags[lag_idx] * avg_dt
                else:
                    time_lag = 0
                
                st.metric("估算滞后时间 (Time Lag)", f"{time_lag:.1f} s", help="正值表示信号2滞后于信号1 (已限制搜索范围 ±180s)")
                
                mask = (lags * avg_dt > -300) & (lags * avg_dt < 300)
                fig_lag = go.Figure()
                fig_lag.add_trace(go.Scatter(x=lags[mask] * avg_dt, y=corr[mask], mode='lines', name='Cross-Correlation'))
                fig_lag.add_vline(x=time_lag, line_color="red", line_dash="dot")
                fig_lag.update_layout(xaxis_title="Lag (seconds)", yaxis_title="Correlation Coefficient")
                st.plotly_chart(fig_lag)