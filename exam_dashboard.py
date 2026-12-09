import os
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import streamlit as st

st.set_page_config(
    page_title="Exam Hall Whispers — Dashboard",
    layout="wide",
)

SUBJECT_COLS = ["MAT", "Phy", "CHE", "DS_Marks", "PY", "dbms", "OS", "Eng"]


def find_excel_file() -> str:
    search_roots = [
        os.getcwd(),
        os.path.expanduser("~/Downloads"),
        os.path.expanduser("~/Desktop"),
        os.path.expanduser("~/Documents"),
    ]
    for base in search_roots:
        if os.path.exists(base):
            for root_dir, _, files in os.walk(base):
                for f in files:
                    if "15_Exam_Hall_Whispers" in f and f.endswith((".xlsx", ".xls")):
                        return os.path.join(root_dir, f)
    return ""


@st.cache_data
def load_and_clean(file_source) -> pd.DataFrame:
    xls = pd.ExcelFile(file_source)
    raw_df = pd.read_excel(xls, sheet_name="Data")

    df = raw_df.copy()
    df["USN_clean"] = df["USN"].astype(str).str.strip().str.upper()

    for col in SUBJECT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    clean_df = df.drop_duplicates(subset=["USN_clean"], keep="first").reset_index(drop=True)

    pct_df = pd.DataFrame(index=clean_df.index)
    pct_df["USN"] = clean_df["USN_clean"]
    pct_df["sec"] = clean_df["sec"].astype(str)
    pct_df["rem"] = clean_df["rem"].fillna("Missing").astype(str)

    for col in ["MAT", "Phy", "DS_Marks", "dbms"]:
        pct_df[col] = clean_df[col]

    pct_df["CHE"] = (clean_df["CHE"] / 50.0) * 100.0
    pct_df["PY"] = np.where(
        clean_df["PY"] > 45,
        clean_df["PY"],
        (clean_df["PY"] / 50.0) * 100.0,
    )
    pct_df["OS"] = np.where(
        clean_df["OS"] > 20,
        clean_df["OS"],
        (clean_df["OS"] / 20.0) * 100.0,
    )
    pct_df["Eng"] = (clean_df["Eng"] / 25.0) * 100.0

    pct_df[SUBJECT_COLS] = pct_df[SUBJECT_COLS].clip(lower=0.0, upper=100.0)
    pct_df["Overall_Avg"] = pct_df[SUBJECT_COLS].mean(axis=1)

    pct_df["Perf_Band"] = pd.cut(
        pct_df["Overall_Avg"],
        bins=[0, 50, 70, 100],
        labels=["Below 50% (At-Risk)", "50%–70% (Average)", "Above 70% (High Performer)"],
        include_lowest=True,
    ).astype(str)

    return pct_df


st.title("Exam Hall Whispers — Student & Subject Analytics Dashboard")

uploaded_file = st.sidebar.file_uploader("Upload 15_Exam_Hall_Whispers.xlsx", type=["xlsx", "xls"])
auto_path = find_excel_file()

if uploaded_file is not None:
    data = load_and_clean(uploaded_file)
elif auto_path:
    st.sidebar.success(f"Loaded: {os.path.basename(auto_path)}")
    data = load_and_clean(auto_path)
else:
    st.warning("Upload `15_Exam_Hall_Whispers.xlsx` in the sidebar to begin.")
    st.stop()

bands = sorted(data["Perf_Band"].unique())
selected_bands = st.sidebar.multiselect("Performance Band", options=bands, default=bands)

remarks_list = sorted(data["rem"].unique())
selected_remarks = st.sidebar.multiselect("Remarks (`rem`)", options=remarks_list, default=remarks_list)

avg_range = st.sidebar.slider("Overall Average Score (%)", 0.0, 100.0, (0.0, 100.0), 1.0)

filtered = data[
    data["Perf_Band"].isin(selected_bands)
    & data["rem"].isin(selected_remarks)
    & (data["Overall_Avg"] >= avg_range[0])
    & (data["Overall_Avg"] <= avg_range[1])
].copy()

if filtered.empty:
    st.error("No students match the current filter selection.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Students Shown", f"{len(filtered)} / {len(data)}")
k2.metric("Class Mean (%)", f"{filtered['Overall_Avg'].mean():.1f}%")
k3.metric("Class Median (%)", f"{filtered['Overall_Avg'].median():.1f}%")
k4.metric("High Performers (>70%)", f"{(filtered['Overall_Avg'] > 70).sum()}")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Subject Correlation Heatmap")
    corr = filtered[SUBJECT_COLS].corr().round(2)
    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    st.plotly_chart(fig_corr, use_container_width=True)

with c2:
    st.subheader("2-D PCA Student Projection")
    pca_df = filtered[SUBJECT_COLS].fillna(filtered[SUBJECT_COLS].median())
    if len(pca_df) >= 3:
        X_scaled = StandardScaler().fit_transform(pca_df)
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_scaled)
        ev = pca.explained_variance_ratio_ * 100.0

        pca_plot = pd.DataFrame({
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "USN": filtered["USN"].values,
            "Overall_Avg": filtered["Overall_Avg"].round(1).values,
            "Perf_Band": filtered["Perf_Band"].values,
        })
        fig_pca = px.scatter(
            pca_plot,
            x="PC1",
            y="PC2",
            color="Overall_Avg",
            hover_data=["USN", "Perf_Band"],
            color_continuous_scale="Viridis",
            labels={"PC1": f"PC1 ({ev[0]:.1f}%)", "PC2": f"PC2 ({ev[1]:.1f}%)"},
        )
        st.plotly_chart(fig_pca, use_container_width=True)
    else:
        st.info("Select at least 3 students for PCA.")

st.subheader("Filtered Student Records")
display_cols = ["USN", "sec", "rem", "Perf_Band", "Overall_Avg"] + SUBJECT_COLS
st.dataframe(
    filtered[display_cols].sort_values("Overall_Avg", ascending=False).round(1),
    use_container_width=True,
    hide_index=True,
)
