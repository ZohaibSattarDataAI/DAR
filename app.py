"""Gradio dashboard for saved traditional and adaptive regression results."""

from pathlib import Path

import gradio as gr

from src.dashboard import error_figure, leaderboard_figure, load_dashboard_data, prediction_figure


ROOT = Path(__file__).resolve().parent
DATA = load_dashboard_data(ROOT)
METRICS = DATA["metrics"]
MODELS = DATA["models"]
SERIES = ["All series", *sorted(DATA["timeline"]["series_id"].astype(str).unique())]
SUMMARY = DATA["summary"]
BEST_MODEL = str(SUMMARY.get("best_model", "Gradient Boosting"))
BASELINE_ROW = METRICS.loc[METRICS["Model"] == BEST_MODEL].iloc[0]
DAR_ROW = METRICS.loc[METRICS["Model"] == "DAR (full)"].iloc[0]


def build_app() -> gr.Blocks:
    head = """
    <script>
      (() => {
        const key = 'dar-dashboard-theme';
        const initial = localStorage.getItem(key) ||
          (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
        const apply = (mode) => {
          document.documentElement.dataset.darTheme = mode;
          localStorage.setItem(key, mode);
          const button = document.getElementById('dar-theme-toggle');
          if (button) button.textContent = mode === 'dark' ? '☀ Light mode' : '☾ Dark mode';
          if (window.Plotly) document.querySelectorAll('.js-plotly-plot').forEach((plot) => {
            window.Plotly.relayout(plot, {
              paper_bgcolor: mode === 'dark' ? '#111e31' : '#ffffff',
              plot_bgcolor: mode === 'dark' ? '#111e31' : '#ffffff',
              'font.color': mode === 'dark' ? '#e5edf8' : '#26354a',
              'xaxis.gridcolor': mode === 'dark' ? '#2a3a50' : '#e8edf3',
              'yaxis.gridcolor': mode === 'dark' ? '#2a3a50' : '#e8edf3'
            });
          });
        };
        addEventListener('DOMContentLoaded', () => {
          apply(initial);
          setTimeout(() => apply(initial), 700);
          document.addEventListener('click', (event) => {
            if (event.target.closest('#dar-theme-toggle')) {
              apply(document.documentElement.dataset.darTheme === 'dark' ? 'light' : 'dark');
            }
          });
        });
      })();
    </script>
    """
    theme = gr.themes.Soft(primary_hue="teal", secondary_hue="blue", neutral_hue="slate")
    with gr.Blocks(title="DAR · Model dashboard", theme=theme, head=head, fill_width=True, css="""
      .gradio-container {max-width:none !important; width:100% !important; padding:24px clamp(16px,3vw,48px) !important;}
      body {background:#f4f7fb;}
      .dash-header {display:flex; align-items:center; gap:16px; padding:22px 26px; margin-bottom:18px;
        border:1px solid #dce5ef; border-radius:18px; background:linear-gradient(112deg,#e6f8f4,#edf2ff 58%,#f7f0ff);}
      .dash-logo {display:grid; place-items:center; width:54px; height:54px; flex:0 0 54px; border-radius:16px;
        background:linear-gradient(140deg,#078577,#2563eb); color:white; font-size:17px; font-weight:800;
        box-shadow:0 6px 16px #0f766e38;}
      .dash-copy {flex:1;}
      .dash-eyebrow {color:#078577; font-size:11px; font-weight:750; letter-spacing:1.1px; text-transform:uppercase;}
      .dash-header h1 {margin:3px 0 5px; color:#17243a; font-size:28px; line-height:1.2;}
      .dash-header p {margin:0; color:#5c6a7d; font-size:14px;}
      #dar-theme-toggle {padding:9px 14px; border:1px solid #cbd5e1; border-radius:999px; background:#fff9;
        color:#223047; font-weight:650; cursor:pointer; white-space:nowrap;}
      #dar-theme-toggle:hover {border-color:#00a78e; color:#078577;}
      .kpi-row .block {border:1px solid #e1e8f0 !important; border-radius:14px !important; box-shadow:0 3px 12px #10223a0a;}
      .section-copy {color:#627086; margin-top:-8px !important;}
      .dash-footer {display:flex; justify-content:space-between; gap:16px; margin-top:22px; padding:15px 4px 2px;
        border-top:1px solid #e2e8f0; color:#65748a; font-size:12px;}
      .dash-footer strong {color:#344256;}
      html[data-dar-theme="dark"] body {background:#091321; color:#e5edf8;}
      html[data-dar-theme="dark"] .gradio-container {background:#091321 !important; color:#e5edf8 !important;}
      html[data-dar-theme="dark"] .block, html[data-dar-theme="dark"] .wrap, html[data-dar-theme="dark"] .tabitem,
      html[data-dar-theme="dark"] .tabs {background:#111e31 !important; border-color:#26364c !important; color:#e5edf8 !important;}
      html[data-dar-theme="dark"] .dash-header {background:linear-gradient(112deg,#102d35,#17233f 58%,#261e40); border-color:#2b3b52;}
      html[data-dar-theme="dark"] .dash-header h1, html[data-dar-theme="dark"] .dash-footer strong {color:#f4f7fc;}
      html[data-dar-theme="dark"] .dash-header p, html[data-dar-theme="dark"] .section-copy,
      html[data-dar-theme="dark"] .dash-footer {color:#a4b3c7 !important;}
      html[data-dar-theme="dark"] .dash-eyebrow {color:#5eead4;}
      html[data-dar-theme="dark"] #dar-theme-toggle {background:#1a2a40; border-color:#354962; color:#e5edf8;}
      html[data-dar-theme="dark"] input, html[data-dar-theme="dark"] select, html[data-dar-theme="dark"] textarea,
      html[data-dar-theme="dark"] table, html[data-dar-theme="dark"] th, html[data-dar-theme="dark"] td
        {background:#0d192a !important; color:#e5edf8 !important; border-color:#2a3a50 !important;}
      @media(max-width:700px) {.gradio-container{padding:14px!important}.dash-header{padding:18px;flex-wrap:wrap}.dash-footer{display:block;line-height:1.8}}
    """) as demo:
        gr.HTML("""
          <header class="dash-header">
            <div class="dash-logo">DAR</div>
            <div class="dash-copy">
              <div class="dash-eyebrow">Sales forecasting · Research results</div>
              <h1>Traditional vs adaptive regression</h1>
              <p>Compare saved model results on the same chronological test set and explore predictions by series.</p>
            </div>
            <button id="dar-theme-toggle" type="button">☾ Dark mode</button>
          </header>
        """)
        with gr.Row(elem_classes=["kpi-row"]):
            gr.Number(value=float(BASELINE_ROW["RMSE"]), label=f"Best traditional · {BEST_MODEL} RMSE ↓", precision=2, interactive=False)
            gr.Number(value=float(DAR_ROW["RMSE"]), label="Final DAR RMSE ↓", precision=2, interactive=False)
            gr.Number(value=float(BASELINE_ROW["R²"]), label=f"{BEST_MODEL} R² ↑", precision=3, interactive=False)
            gr.Number(value=float(DAR_ROW["R²"]), label="Final DAR R² ↑", precision=3, interactive=False)

        with gr.Tab("Overview"):
            gr.Markdown("## Test set model comparison\nTraditional models and the final DAR system, scored on the same saved test rows.", elem_classes=["section-copy"])
            gr.Plot(value=leaderboard_figure(DATA), label="RMSE leaderboard")
            with gr.Row(equal_height=True):
                with gr.Column(scale=7):
                    traditional = METRICS[METRICS["Group"] != "Adaptive regression"].drop(columns="Group").round(3)
                    gr.Dataframe(value=traditional, label="Traditional and online baseline results", interactive=False, wrap=True)
                with gr.Column(scale=5):
                    adaptive = METRICS[METRICS["Group"] == "Adaptive regression"].drop(columns="Group").round(3)
                    gr.Dataframe(value=adaptive, label="Final DAR and ablation results", interactive=False, wrap=True)
            gr.Markdown(
                f"Evaluation uses **{SUMMARY.get('protocol', {}).get('n_test_rows', len(DATA['timeline'])):,}** chronological test rows. "
                "Lower RMSE, MAE and sMAPE are better; higher R² is better.",
                elem_classes=["section-copy"],
            )

        with gr.Tab("Prediction explorer"):
            gr.Markdown("## Inspect actual and predicted sales\nChoose models and a series to compare their saved prediction traces.", elem_classes=["section-copy"])
            with gr.Row():
                model_picker = gr.Dropdown(choices=MODELS, value=[BEST_MODEL, "DAR (full)"], multiselect=True, label="Models")
                series_picker = gr.Dropdown(choices=SERIES, value="All series", label="Series")
            plot = gr.Plot(value=prediction_figure(DATA, [BEST_MODEL, "DAR (full)"], "All series"), label="Actual vs predicted")
            gr.Markdown("All series displays daily means across series. Choose one series for its individual daily sales.", elem_classes=["section-copy"])

            def update_predictions(models, series):
                return prediction_figure(DATA, models, series)

            def update_errors(models):
                return error_figure(DATA, models)

            model_picker.change(update_predictions, inputs=[model_picker, series_picker], outputs=plot)
            series_picker.change(update_predictions, inputs=[model_picker, series_picker], outputs=plot)

        with gr.Tab("Error trends"):
            gr.Markdown("## Daily prediction error\nCompare how each model’s mean absolute error changes through the test period.", elem_classes=["section-copy"])
            error_picker = gr.Dropdown(choices=MODELS, value=[BEST_MODEL, "DAR (full)"], multiselect=True, label="Models")
            error_plot = gr.Plot(value=error_figure(DATA, [BEST_MODEL, "DAR (full)"]), label="Daily mean absolute error")
            error_picker.change(update_errors, inputs=error_picker, outputs=error_plot)

        with gr.Accordion("Experiment details", open=False):
            gr.Markdown(
                f"- Best saved traditional model: **{BEST_MODEL}**\n"
                f"- Test protocol: **{SUMMARY.get('protocol', {}).get('split', 'chronological')}**\n"
                "- Dashboard uses saved prediction files and does not train or modify models."
            )
        gr.HTML("""
          <footer class="dash-footer">
            <span><strong>DAR research dashboard</strong> · Saved experiment viewer</span>
            <span>Same test split · Interactive model and series comparisons</span>
          </footer>
        """)
    return demo


if __name__ == "__main__":
    build_app().launch()
