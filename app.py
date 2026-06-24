import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(
    page_title="Pancreatic Cancer AI Treatment Response",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #faf9ff 0%, #f2f3f7 100%);
        color: #25233a;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #eeeaff 0%, #f5f5f7 100%);
        border-right: 1px solid #d9d5e8;
    }

    [data-testid="stSidebar"] * {
        color: #302c4a !important;
    }

    .main-title {
    font-size: 110px;
    font-weight: 850;
    color: #282542;
    margin: 0;
    line-height: 1.08;
    letter-spacing: 0px;
    word-spacing: 0px;
    white-space: nowrap;
   }

    .main-title span {
    color: #7b6bd6;
    margin-left: 8px;
   }

    .sub-title {
        color: #656174;
        font-size: 26px;
        margin-top: 12px;
        margin-bottom: 18px;
    }

    .notice-box {
        display: inline-flex;
        align-items: center;
        gap: 10px;
        background-color: #faf9ff;
        border: 1px solid #ddd8f2;
        border-radius: 14px;
        padding: 10px 16px;
        color: #5f5978;
        font-size: 14px;
        line-height: 1.4;
        margin-bottom: 20px;
    }

    .notice-icon {
        font-size: 24px;
    }

    .section-title {
        color: #6557bb;
        font-size: 26px;
        font-weight: 800;
        margin: 0 0 8px 0;
    }

    .section-box {
        background-color: rgba(255, 255, 255, 0.88);
        border: 1px solid #e1deeb;
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 12px;
        box-shadow: 0 3px 12px rgba(80, 70, 110, 0.05);
    }

    .dashboard-card {
        background: linear-gradient(135deg, #f1edff 0%, #f8f8fb 100%);
        border: 1px solid #ded8f2;
        border-radius: 14px;
        padding: 12px 14px;
        text-align: center;
        min-height: 84px;
    }

    .dashboard-card h4 {
        color: #68627b;
        margin: 0;
        font-size: 15px;
        font-weight: 700;
    }

    .dashboard-card h2 {
        color: #4f43a8;
        margin: 8px 0 0 0;
        font-size: 28px;
        font-weight: 800;
    }

    .result-message {
        display: inline-block;
        background-color: #f2efff;
        border: 1px solid #9d91d9;
        color: #493b98;
        border-radius: 9px;
        padding: 7px 12px;
        font-size: 14px;
        font-weight: 700;
        margin: 6px 0 18px 0;
    }

    .stButton > button {
        background: linear-gradient(90deg, #9b8ae5 0%, #747a91 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        height: 46px !important;
        font-size: 17px !important;
        font-weight: 700 !important;
    }

    .stButton > button:hover {
        background: linear-gradient(90deg, #8876d8 0%, #62697e 100%) !important;
        color: white !important;
    }

    div[data-testid="stNumberInput"] input {
        background-color: #ffffff;
        border: 1px solid #d8d3e8;
        border-radius: 8px;
        color: #302c4a;
    }

    div[data-testid="stNumberInput"] label {
        color: #403a59;
        font-weight: 650;
        font-size: 14px;
    }

    .sidebar-heading {
        color: #5c50af !important;
        font-size: 22px;
        font-weight: 800;
        margin-top: 15px;
    }

    .sidebar-step {
        background-color: rgba(255,255,255,0.62);
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 8px;
        font-weight: 600;
    }

    div[data-testid="stAlert"] {
        background-color: #f5f1ff !important;
        border: 1px solid #a99ce5 !important;
        border-radius: 10px !important;
    }

    div[data-testid="stAlert"] p {
        color: #493b98 !important;
        font-size: 16px !important;
        font-weight: 700 !important;
    }

    div[data-testid="stDownloadButton"] button {
        background: linear-gradient(90deg, #9b8ae5 0%, #747a91 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        height: 46px !important;
        font-size: 17px !important;
        font-weight: 700 !important;
    }

    div[data-testid="stDownloadButton"] button * {
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

model = joblib.load("pancreatic_rf.pkl")

genes = [
    "AC010226.4", "AC139452.2", "ATM", "BRCA1", "BRCA2",
    "CDKN2A", "EGFR", "KRAS", "LINC00346", "PALB2",
    "PES1P2", "PPEF2", "RP11-179A10.1", "RP11-248J23.5",
    "RP11-297K8.2", "RP11-474C8.8", "SMAD4", "TP53", "Z83001.1"
]

st.markdown(
    '<p class="main-title">🧬 Pancreatic Cancer <span>AI Treatment Response</span></p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-title">Gene-expression based prediction of treatment response</p>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="notice-box">
        <span class="notice-icon">🛡️</span>
        <span>
            For educational and research purposes only.<br>
            Not for real clinical decision-making.
        </span>
    </div>
    """,
    unsafe_allow_html=True
)

with st.sidebar:
    st.markdown(
        '<p class="sidebar-heading">🧬 AI Model Overview</p>',
        unsafe_allow_html=True
    )
    st.write("**Algorithm**")
    st.write("Random Forest Classifier")
    st.write("**Input**")
    st.write("19 gene-expression values")
    st.write("**Output**")
    st.write("Response / Non-response")

    st.divider()

    st.markdown(
        '<p class="sidebar-heading">How to use</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sidebar-step">① Enter all 19 gene-expression values</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sidebar-step">② Click Predict Response</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sidebar-step">③ View the result and charts</div>',
        unsafe_allow_html=True
    )

st.markdown('<div class="section-box">', unsafe_allow_html=True)

st.markdown(
    '<p class="section-title">1. Enter Gene Expression Values</p>',
    unsafe_allow_html=True
)

st.caption(
    "Unit: Gene expression value | "
    "Enter values in the same data format used to train the model."
)

data = {}
col1, col2, col3 = st.columns(3)

for i, gene in enumerate(genes):
    with [col1, col2, col3][i % 3]:
        data[gene] = st.number_input(
            f"{gene} (expression value)",
            value=None,
            placeholder="Enter gene expression value",
            key=f"input_{gene}"
        )

st.markdown('</div>', unsafe_allow_html=True)

if st.button("🔍 Predict Response", use_container_width=True):
    missing_genes = [gene for gene, value in data.items() if value is None]

    if missing_genes:
        st.warning(
            f"⚠️ Please complete all 19 gene values before predicting. "
            f"You still need to enter {len(missing_genes)} values."
        )

    else:
        input_df = pd.DataFrame([data])
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]

        nonresponse_probability = probability[0] * 100
        response_probability = probability[1] * 100
        predicted_text = "Response" if prediction == 1 else "Non-response"

        st.markdown(
            '<p class="section-title">2. AI Prediction Summary</p>',
            unsafe_allow_html=True
        )

        card1, card2, card3 = st.columns(3)

        with card1:
            st.markdown(
                f"""
                <div class="dashboard-card">
                    <h4>AI Prediction Result</h4>
                    <h2>{predicted_text}</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

        with card2:
            st.markdown(
                f"""
                <div class="dashboard-card">
                    <h4>Response Probability</h4>
                    <h2>{response_probability:.1f}%</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

        with card3:
            st.markdown(
                f"""
                <div class="dashboard-card">
                    <h4>Non-response Probability</h4>
                    <h2>{nonresponse_probability:.1f}%</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

        if prediction == 1:
            st.markdown(
                '<div class="result-message">✓ The AI model predicts a higher likelihood of treatment response.</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="result-message">! The AI model predicts a higher likelihood of non-response.</div>',
                unsafe_allow_html=True
            )

        graph1, graph2, graph3 = st.columns(3)

        with graph1:
            st.markdown(
                '<p class="section-title">3. Prediction Probability</p>',
                unsafe_allow_html=True
            )

            probability_df = pd.DataFrame({
                "Outcome": ["Response", "Non-response"],
                "Probability": [response_probability, nonresponse_probability]
            })

            fig_probability = px.bar(
                probability_df,
                x="Outcome",
                y="Probability",
                color="Outcome",
                text="Probability",
                color_discrete_map={
                    "Response": "#7967cf",
                    "Non-response": "#72798d"
                }
            )

            fig_probability.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
                textfont=dict(color="#2d2747", size=14)
            )

            fig_probability.update_layout(
                height=300,
                yaxis_title="Probability (%)",
                xaxis_title="",
                showlegend=False,
                yaxis_range=[0, 100],
                plot_bgcolor="white",
                paper_bgcolor="white",
                font_color="#2d2747",
                margin=dict(l=48, r=15, t=20, b=50),
                font=dict(size=12, color="#2d2747"),
                xaxis=dict(
                    tickfont=dict(color="#2d2747", size=12),
                    title_font=dict(color="#2d2747", size=13)
                ),
                yaxis=dict(
                    tickfont=dict(color="#2d2747", size=12),
                    title_font=dict(color="#2d2747", size=13)
                )
            )

            fig_probability.update_xaxes(
                showgrid=False,
                linecolor="#756c8f",
                showline=True
            )
            fig_probability.update_yaxes(
                showgrid=True,
                gridcolor="#ded9ed",
                linecolor="#756c8f",
                showline=True
            )

            st.plotly_chart(
                fig_probability,
                use_container_width=True,
                config={"displayModeBar": False}
            )

        with graph2:
            st.markdown(
                '<p class="section-title">4. Gene Expression Profile</p>',
                unsafe_allow_html=True
            )

            expression_df = pd.DataFrame({
                "Gene": list(data.keys()),
                "Expression value": list(data.values())
            }).sort_values(
                by="Expression value",
                ascending=True
            )

            fig_expression = px.bar(
                expression_df,
                x="Expression value",
                y="Gene",
                orientation="h",
                color_discrete_sequence=["#7967cf"]
            )

            fig_expression.update_layout(
                height=300,
                xaxis_title="Expression value",
                yaxis_title="",
                showlegend=False,
                plot_bgcolor="white",
                paper_bgcolor="white",
                font_color="#2d2747",
                margin=dict(l=105, r=15, t=20, b=50),
                font=dict(size=11, color="#2d2747"),
                xaxis=dict(
                    tickfont=dict(color="#2d2747", size=11),
                    title_font=dict(color="#2d2747", size=13)
                ),
                yaxis=dict(
                    tickfont=dict(color="#2d2747", size=10),
                    title_font=dict(color="#2d2747", size=12)
                )
            )

            fig_expression.update_xaxes(
                showgrid=True,
                gridcolor="#ded9ed",
                linecolor="#756c8f",
                showline=True
            )
            fig_expression.update_yaxes(
                showgrid=False,
                linecolor="#756c8f",
                showline=True
            )

            st.plotly_chart(
                fig_expression,
                use_container_width=True,
                config={"displayModeBar": False}
            )

        with graph3:
            st.markdown(
                '<p class="section-title">5. Top Important Genes</p>',
                unsafe_allow_html=True
            )

            importance_df = pd.DataFrame({
                "Gene": genes,
                "Importance": model.feature_importances_
            }).sort_values(
                by="Importance",
                ascending=True
            ).tail(10)

            fig_importance = px.bar(
                importance_df,
                x="Importance",
                y="Gene",
                orientation="h",
                color_discrete_sequence=["#6657b7"]
            )

            fig_importance.update_layout(
                height=300,
                xaxis_title="Importance",
                yaxis_title="",
                showlegend=False,
                plot_bgcolor="white",
                paper_bgcolor="white",
                font_color="#2d2747",
                margin=dict(l=105, r=15, t=20, b=50),
                font=dict(size=11, color="#2d2747"),
                xaxis=dict(
                    tickfont=dict(color="#2d2747", size=11),
                    title_font=dict(color="#2d2747", size=13)
                ),
                yaxis=dict(
                    tickfont=dict(color="#2d2747", size=11),
                    title_font=dict(color="#2d2747", size=12)
                )
            )

            fig_importance.update_xaxes(
                showgrid=True,
                gridcolor="#ded9ed",
                linecolor="#756c8f",
                showline=True
            )
            fig_importance.update_yaxes(
                showgrid=False,
                linecolor="#756c8f",
                showline=True
            )

            st.plotly_chart(
                fig_importance,
                use_container_width=True,
                config={"displayModeBar": False}
            )

        result_df = pd.DataFrame({
            "Prediction": [predicted_text],
            "Response probability (%)": [response_probability],
            "Non-response probability (%)": [nonresponse_probability]
        })

        st.download_button(
            label="⬇ Download AI Result (CSV)",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="prediction_result.csv",
            mime="text/csv",
            use_container_width=True
        )