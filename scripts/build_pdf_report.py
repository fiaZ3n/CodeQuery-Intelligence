"""Build the complete DIU-formatted CodeQuery Intelligence NLP Project Report PDF."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "docs" / "report_assets"
RESULTS_PATH = ASSETS_DIR / "experiments_results.json"
HTML_OUT = ROOT / "docs" / "CodeQuery_Intelligence_NLP_Project_Report.html"
PDF_OUT = ROOT / "docs" / "CodeQuery_Intelligence_NLP_Project_Report.pdf"
BRAVE_BIN = "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"


def _img_data_uri(path: Path) -> str:
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.2f}%"


def build_html(data: dict) -> str:
    eda = data["eda"]
    models = data["models"]
    tuning = data["tuning_comparisons"]
    per_tag_f1 = data["per_tag_f1"]
    xai_local = data.get("xai_local_example")
    so_cls = data.get("supplementary_so_classification")
    so_tfidf = data.get("supplementary_so_tfidf")
    so_sbert = data.get("supplementary_so_sbert")

    logo_diu = _img_data_uri(ASSETS_DIR / "image1.png")
    logo_cse = _img_data_uri(ASSETS_DIR / "image2.png")
    fig1 = _img_data_uri(ASSETS_DIR / "fig1_tag_distribution.png")
    fig2 = _img_data_uri(ASSETS_DIR / "fig2_length_histogram.png")
    fig3 = _img_data_uri(ASSETS_DIR / "fig3_wordcloud_tokens.png")
    fig4 = _img_data_uri(ASSETS_DIR / "fig4_tag_cooccurrence.png")
    fig5 = _img_data_uri(ASSETS_DIR / "fig5_model_comparison.png")
    fig6 = _img_data_uri(ASSETS_DIR / "fig6_roc_curves.png")
    fig7 = _img_data_uri(ASSETS_DIR / "fig7_per_tag_cm.png")
    fig8 = _img_data_uri(ASSETS_DIR / "fig8_xai_importance.png")
    app_screen_analyze = _img_data_uri(ASSETS_DIR / "screen_analyze.png")
    app_screen_overview = _img_data_uri(ASSETS_DIR / "screen_overview.png")

    members = [
        ("1", "232-15-429", "Sumona Sharmin Riya"),
        ("2", "232-15-313", "Nusrat Jahan Sheen"),
        ("3", "232-15-758", "Afia Fahmida"),
        ("4", "232-15-868", "Anup Barman"),
        ("5", "232-15-778", "Arpita Rahman"),
    ]

    submitted_rows = "\n".join(
        f"<tr><td class='center'>{sl}</td><td class='mono center'>{sid}</td><td>{html.escape(name)}</td></tr>"
        for sl, sid, name in members
    )
    rubric_rows = "\n".join(
        f"<tr><td class='center'>{sl}</td><td class='mono center'>{sid}</td>"
        "<td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        for sl, sid, _ in members
    )

    model_rows = "\n".join(
        f"""<tr>
            <td><strong>{html.escape(m['model'])}</strong></td>
            <td>{html.escape(m['family'])}</td>
            <td class="mono">{_pct(m['exact_match_accuracy'])}</td>
            <td class="mono">{_pct(m['micro_precision'])}</td>
            <td class="mono">{_pct(m['micro_recall'])}</td>
            <td class="mono"><strong>{_pct(m['micro_f1'])}</strong></td>
            <td class="mono">{_pct(m['macro_f1'])}</td>
            <td class="mono">{m['hamming_loss']:.4f}</td>
            <td class="mono">{m['micro_roc_auc']:.4f}</td>
            <td class="mono">{m['macro_roc_auc']:.4f}</td>
        </tr>"""
        for m in models
    )

    tuning_rows = "\n".join(
        f"""<tr>
            <td><strong>{html.escape(t['model'])}</strong><br><span class="small">{html.escape(t['method'])}</span></td>
            <td><span class="small">{html.escape(t['before_params'])}</span></td>
            <td class="mono">{_pct(t['before']['micro_f1'])} / {_pct(t['before']['macro_f1'])}</td>
            <td><span class="small">{html.escape(t['after_params'])}</span></td>
            <td class="mono"><strong>{_pct(t['after']['micro_f1'])} / {_pct(t['after']['macro_f1'])}</strong></td>
            <td class="mono">{(t['after']['micro_f1'] - t['before']['micro_f1']) * 100:+.2f} pp</td>
        </tr>"""
        for t in tuning
    )

    per_tag_rows = "\n".join(
        f"""<tr>
            <td>{html.escape(tag)}</td>
            <td class="mono">{eda['tag_counts'].get(tag, 0):,}</td>
            <td class="mono">{_pct(score)}</td>
        </tr>"""
        for tag, score in sorted(per_tag_f1.items(), key=lambda x: -x[1])
    )

    top_uni_str = ", ".join(f"<code>{html.escape(tok)}</code> ({cnt:,})" for tok, cnt in eda["top_unigrams"][:8])
    top_bi_str = ", ".join(f"<code>{html.escape(bg)}</code> ({cnt:,})" for bg, cnt in eda["top_bigrams"][:6])

    local_xai_html = ""
    if xai_local:
        contribs = "".join(
            f"<tr><td><code>{html.escape(c['feature'])}</code></td><td class='mono'>+{c['contribution']:.4f}</td></tr>"
            for c in xai_local["top_contributions"][:6]
        )
        local_xai_html = f"""
        <div class="box">
            <strong>Local Instance Explanation (Held-Out Test Sample #{xai_local['sample_index']}):</strong>
            True Tags: <code>{html.escape(', '.join(xai_local['true_tags']))}</code> &middot;
            Predicted Probability for <code>binary search</code>: <strong>{_pct(xai_local['binary_search_prob'])}</strong>
            <pre class="code">{html.escape(xai_local['code_snippet'])}...</pre>
            <table>
                <caption>Table 5: Top Local Feature Contributions Driving the 'binary search' Prediction</caption>
                <thead><tr><th>Feature (Word/Char N-Gram)</th><th>Contribution (TF-IDF &times; Coef)</th></tr></thead>
                <tbody>{contribs}</tbody>
            </table>
        </div>
        """

    so_section_html = ""
    if so_cls and so_tfidf and so_sbert:
        so_rows = "\n".join(
            f"<tr><td>{html.escape(e['model_name'])}</td>"
            f"<td class='mono'>{_pct(e['test_metrics']['accuracy'])}</td>"
            f"<td class='mono'>{_pct(e['test_metrics']['macro_precision'])}</td>"
            f"<td class='mono'>{_pct(e['test_metrics']['macro_recall'])}</td>"
            f"<td class='mono'>{_pct(e['test_metrics']['macro_f1'])}</td></tr>"
            for e in so_cls["experiments"]
        )
        so_section_html = f"""
        <h3>11.3 Supplementary Stack Overflow Classification &amp; Duplicate Retrieval Benchmarks</h3>
        <p>In addition to the primary source-code algorithm predictor, the project pipeline evaluated single-label question categorization on 2,699 Stack Overflow questions (N = 360 held-out test split, 7 categories) and duplicate retrieval on 120 verified duplicate queries (K = 5):</p>
        <table>
            <caption>Table 4a: Supplementary Stack Overflow 7-Class Question Classification (Held-Out Test Set)</caption>
            <thead><tr><th>Model</th><th>Accuracy</th><th>Macro Precision</th><th>Macro Recall</th><th>Macro F1</th></tr></thead>
            <tbody>{so_rows}</tbody>
        </table>
        <table>
            <caption>Table 4b: Duplicate Question Retrieval Comparison (120 Test Duplicate Queries, K = 5)</caption>
            <thead><tr><th>Method</th><th>Precision@5</th><th>Recall@5</th><th>F1 @ Threshold</th><th>Avg Search Latency</th></tr></thead>
            <tbody>
                <tr><td>TF-IDF + Cosine Similarity</td><td class="mono">{_pct(so_tfidf['test_eval']['precision_at_k'])}</td><td class="mono">{_pct(so_tfidf['test_eval']['recall_at_k'])}</td><td class="mono">{_pct(so_tfidf['test_eval']['f1_at_threshold'])}</td><td class="mono">{so_tfidf['test_eval']['avg_retrieval_latency_ms']:.2f} ms</td></tr>
                <tr><td>Sentence-BERT (all-MiniLM-L6-v2)</td><td class="mono">{_pct(so_sbert['test_eval']['precision_at_k'])}</td><td class="mono">{_pct(so_sbert['test_eval']['recall_at_k'])}</td><td class="mono">{_pct(so_sbert['test_eval']['f1_at_threshold'])}</td><td class="mono">{so_sbert['test_eval']['avg_retrieval_latency_ms']:.2f} ms</td></tr>
            </tbody>
        </table>
        """

    screenshots_html = ""
    if app_screen_analyze or app_screen_overview:
        screenshots_html = f"""
        <div class="fig-grid">
            {f'<figure><img src="{app_screen_analyze}" alt="Analyze Code UI"/><figcaption>Figure 9: Live Analyze Code Interface (Glassy Lunar Theme)</figcaption></figure>' if app_screen_analyze else ''}
            {f'<figure><img src="{app_screen_overview}" alt="Overview UI"/><figcaption>Figure 10: Live System Overview Dashboard</figcaption></figure>' if app_screen_overview else ''}
        </div>
        """

    best_model = models[0]
    dl_best = max([m for m in models if "CNN" in m["family"] or "RNN" in m["family"] or "Transformer" in m["family"]], key=lambda m: m["micro_f1"])

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CodeQuery Intelligence — NLP Project Report</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
    @bottom-center {{
      content: "Page " counter(page) " of " counter(pages);
      font-size: 8.5pt;
      color: #555;
      font-family: 'Times New Roman', Georgia, serif;
    }}
  }}
  @page :first {{
    margin: 12mm 15mm 12mm 15mm;
    @bottom-center {{ content: ""; }}
  }}
  body {{
    font-family: 'Times New Roman', Georgia, serif;
    font-size: 10.5pt;
    line-height: 1.45;
    color: #1A1A1A;
    margin: 0;
  }}
  /* Cover Page (DIU NLP Project Evaluation Sheet) */
  .cover-page {{
    page-break-after: always;
    font-family: Arial, Helvetica, sans-serif;
    font-size: 9.8pt;
    line-height: 1.3;
  }}
  .diu-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 2px solid #124076;
    padding-bottom: 8px;
    margin-bottom: 10px;
  }}
  .diu-header img {{
    height: 62px;
    width: auto;
  }}
  .diu-title-block {{
    text-align: center;
    flex: 1;
    padding: 0 10px;
  }}
  .diu-title-block h1 {{
    margin: 0;
    font-size: 14.5pt;
    color: #124076;
    font-weight: 700;
  }}
  .diu-title-block p {{
    margin: 2px 0;
    font-size: 9.5pt;
    color: #222;
    font-weight: 600;
  }}
  .eval-banner {{
    text-align: center;
    background: #EFF4FA;
    border: 1.5px solid #124076;
    padding: 6px 8px;
    margin: 8px 0 10px 0;
  }}
  .eval-banner h2 {{
    margin: 0;
    font-size: 12pt;
    color: #124076;
    letter-spacing: 0.4px;
  }}
  .eval-banner p {{
    margin: 2px 0 0 0;
    font-size: 9pt;
    font-weight: 600;
    color: #333;
  }}
  .top-table {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 8px;
    font-size: 9.2pt;
  }}
  .top-table th, .top-table td {{
    border: 1px solid #444;
    padding: 4.5px 6px;
    vertical-align: middle;
  }}
  .top-table th {{
    background: #F1F5F9;
    font-weight: 700;
    text-align: left;
  }}
  .section-bar {{
    font-weight: 700;
    background: #124076;
    color: #fff;
    padding: 3px 6px;
    font-size: 9.2pt;
    margin: 8px 0 0 0;
  }}
  .rubric-note {{
    font-size: 8.4pt;
    margin: 6px 0 18px 0;
    color: #222;
  }}
  .sig-line {{
    text-align: right;
    font-size: 9.5pt;
    font-weight: 600;
    margin-top: 22px;
  }}

  /* Report Body */
  .report-body h2 {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 12.5pt;
    color: #124076;
    border-bottom: 1.2px solid #C8D6E5;
    padding-bottom: 3px;
    margin: 16px 0 6px 0;
    page-break-after: avoid;
  }}
  .report-body h3 {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 10.8pt;
    color: #1E3A5F;
    margin: 10px 0 4px 0;
    page-break-after: avoid;
  }}
  .report-body p {{
    margin: 0 0 7px 0;
    text-align: justify;
  }}
  .report-body ul, .report-body ol {{
    margin: 4px 0 8px 0;
    padding-left: 20px;
  }}
  .report-body li {{
    margin-bottom: 3px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-size: 8.6pt;
    page-break-inside: avoid;
  }}
  caption {{
    font-weight: 700;
    font-size: 9pt;
    color: #124076;
    margin-bottom: 4px;
    text-align: left;
  }}
  th, td {{
    border: 1px solid #B8C4D0;
    padding: 4px 5px;
    text-align: left;
  }}
  thead th {{
    background: #EEF3F8;
    color: #124076;
    font-weight: 700;
  }}
  .center {{ text-align: center; }}
  .mono {{ font-family: 'Courier New', monospace; font-size: 8.3pt; }}
  .small {{ font-size: 7.9pt; color: #444; }}
  figure {{
    margin: 10px 0 12px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    max-height: 290px;
    border: 1px solid #D0D7DE;
    border-radius: 4px;
  }}
  figcaption {{
    font-size: 8.6pt;
    color: #333;
    font-weight: 600;
    margin-top: 4px;
  }}
  .fig-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  .box {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 3.5px solid #124076;
    padding: 8px 10px;
    margin: 8px 0 10px 0;
    page-break-inside: avoid;
  }}
  pre.code {{
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    padding: 6px;
    font-family: 'Courier New', monospace;
    font-size: 7.8pt;
    white-space: pre-wrap;
    margin: 5px 0;
  }}
  code {{
    font-family: 'Courier New', monospace;
    font-size: 8.8pt;
    background: #F1F5F9;
    padding: 0 3px;
    border-radius: 2px;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<!-- PAGE 1: DIU NLP PROJECT EVALUATION SHEET -->
<section class="cover-page">
  <div class="diu-header">
    <img src="{logo_diu}" alt="DIU Crest" />
    <div class="diu-title-block">
      <h1>Daffodil International University</h1>
      <p>Department of Computer Science and Engineering</p>
      <p>Faculty of Science and Information Technology</p>
    </div>
    <img src="{logo_cse}" alt="Department of CSE Logo" />
  </div>

  <div class="eval-banner">
    <h2>NLP PROJECT EVALUATION SHEET</h2>
    <p>Group Assessment - Individual Student Rubric-wise Marks</p>
  </div>

  <table class="top-table">
    <tr>
      <td style="width:50%;"><strong>Course Code:</strong> ______________________</td>
      <td style="width:50%;"><strong>Course Title:</strong> Natural Language Processing</td>
    </tr>
    <tr>
      <td><strong>Semester:</strong> ________________________</td>
      <td><strong>Section:</strong> ________________________</td>
    </tr>
    <tr>
      <td colspan="2"><strong>Topic/Title:</strong> CodeQuery Intelligence: Source-Code Multi-Label Algorithm &amp; Technique Classification Using Classical ML, Deep Learning, and Transformers</td>
    </tr>
  </table>

  <div class="section-bar">Submitted To</div>
  <table class="top-table">
    <tr>
      <td style="width:26%;"><strong>Teacher Name:</strong></td>
      <td>Samia Nawshin</td>
    </tr>
    <tr>
      <td><strong>Designation:</strong></td>
      <td>Assistant Professor, Department of Computer Science and Engineering</td>
    </tr>
  </table>

  <div class="section-bar">Submitted By</div>
  <table class="top-table">
    <thead>
      <tr>
        <th class="center" style="width:8%;">SL</th>
        <th class="center" style="width:28%;">ID</th>
        <th>Name</th>
      </tr>
    </thead>
    <tbody>
      {submitted_rows}
    </tbody>
  </table>

  <p style="font-weight:700; margin:10px 0 4px 0; font-size:9.3pt;">
    Group Members Rubric-wise Marks: <span style="font-weight:400; font-style:italic;">(To be filled out by the course teacher)</span>
  </p>

  <table class="top-table" style="font-size:8.4pt;">
    <thead>
      <tr>
        <th colspan="2" class="center">Assessment Type</th>
        <th class="center">Individual (1)</th>
        <th colspan="4" class="center">Group Assessment (4)</th>
        <th></th>
      </tr>
      <tr>
        <th class="center" style="width:5%;">SL</th>
        <th class="center" style="width:16%;">Student ID</th>
        <th class="center">Relevant<br>Knowledge (1)</th>
        <th class="center">Defining Problem<br>Statement (1)</th>
        <th class="center">Use of Appropriate<br>Method / Formula (2)</th>
        <th class="center">Findings /<br>Solution (1)</th>
        <th class="center" style="width:8%;">Total<br>(5)</th>
        <th class="center" style="width:13%;">Remarks</th>
      </tr>
    </thead>
    <tbody>
      {rubric_rows}
    </tbody>
  </table>

  <p class="rubric-note">
    <strong>Assessment Note:</strong> Relevant Knowledge (1 mark) will be assessed individually through questions on each student's contribution and understanding. The remaining criteria (4 marks) will be assessed as a group.
  </p>

  <div class="sig-line">
    Course Teacher Signature with Date: __________________________
  </div>
</section>

<!-- REPORT BODY -->
<main class="report-body">

  <h2>2. Abstract</h2>
  <p>
    Automated identification of algorithmic paradigms and problem-solving techniques from raw source code is valuable for competitive programming analysis, intelligent tutoring systems, and code-repository indexing. Unlike natural-language problem descriptions, raw source code exhibits compact operator semantics, identifier conventions, and control-flow idioms without explicit prose hints. In this project, we design and implement <strong>CodeQuery Intelligence</strong>, an end-to-end Natural Language Processing (NLP) system formulated as a <strong>multi-label text classification</strong> task over 12 algorithmic techniques defined in <code>tags.md</code>. Using 9,185 accepted (<code>verdict="OK"</code>) source-code submissions spanning 1,796 unique Codeforces problems from the public Hugging Face <code>MatrixStudio/Codeforces-Python-Submissions</code> corpus, we enforce strict problem-level group splitting (6,389 train, 1,337 validation, 1,459 test) and comment-stripping preprocessing that preserves floor-division (<code>//</code>) and bitwise operators. We evaluate <strong>10 distinct models across 7 algorithm families</strong>—including Linear Models, Naive Bayes, Decision Trees, Random Forest, XGBoost, PyTorch 1D-CNN, PyTorch BiGRU, and a Transformer encoder (<code>all-MiniLM-L6-v2</code> + MLP). Tuned <strong>{html.escape(best_model['model'])}</strong> achieves the highest held-out test Micro F1 of <strong>{_pct(best_model['micro_f1'])}</strong> (Micro ROC-AUC <strong>{best_model['micro_roc_auc']:.4f}</strong>), closely followed by <strong>XGBoost (OvR)</strong> at <strong>59.93%</strong> Micro F1 and the highest Micro ROC-AUC (<strong>0.9097</strong>), while <strong>{html.escape(dl_best['model'])}</strong> achieves the highest Macro F1 (<strong>{_pct(dl_best['macro_f1'])}</strong>) and <strong>56.71%</strong> Micro F1. Explainable AI (XAI) coefficient attribution confirms that predictions rely on genuine algorithmic code idioms (e.g., <code>//</code>, <code>mid</code>, <code>while</code> for <em>binary search</em>; <code>dp</code>, <code>dp i</code>, <code>prev</code> for <em>dp</em>; <code>&amp;</code>, <code>&lt;&lt;</code>, <code>bin</code>, <code>^</code> for <em>bitmasks</em>). Finally, we deploy the code-only predictor in a modular FastAPI + SQLite + React/TypeScript web application.
  </p>

  <h2>3. Introduction</h2>
  <h3>3.1 Problem Definition &amp; NLP Task Formulation</h3>
  <p>
    Competitive programming and software engineering platforms host millions of source-code solutions implementing combinations of algorithms such as dynamic programming, binary search, greedy strategies, two pointers, bitmasks, and sorting. Manually annotating source code with algorithmic tags is time-consuming and inconsistent. We formulate this problem as <strong>supervised multi-label text classification</strong>: given a raw source-code snippet <em>C</em> (with natural-language comments removed), predict a binary indicator vector <em>y &isin; {{0, 1}}<sup>12</sup></em> corresponding to the 12 <em>Algorithms &amp; Techniques</em> tags (<code>implementation</code>, <code>greedy</code>, <code>dp</code>, <code>brute force</code>, <code>constructive algorithms</code>, <code>divide and conquer</code>, <code>binary search</code>, <code>two pointers</code>, <code>bitmasks</code>, <code>meet-in-the-middle</code>, <code>ternary search</code>, and <code>sortings</code>). Each code submission may simultaneously employ multiple techniques (average 1.61 tags per snippet), making multi-label classification strictly necessary rather than single-class categorization.
  </p>
  <h3>3.2 Motivation &amp; Expected Output</h3>
  <p>
    Predicting techniques strictly from code—rather than from problem statements—prevents models from memorizing story keywords (e.g., "ladder", "treehouse") and tests whether NLP representations capture computational patterns. For any submitted code snippet, the end-to-end system outputs: (1) predicted algorithmic tags exceeding a validation-tuned threshold, (2) top-5 ranked candidate tags for borderline decisions, and (3) a preprocessed token preview.
  </p>

  <h2>4. Literature Review / Related Work</h2>
  <p>
    Source-code classification sits at the intersection of NLP and software engineering. Early work by Hindle et al. [1] demonstrated that source code exhibits strong statistical regularity ("naturalness") analogous to natural language, making n-gram and TF-IDF representations surprisingly competitive baselines. Allamanis et al. [2] surveyed probabilistic and neural models of code, highlighting the trade-off between token/subword lexical models and syntax-aware sequence architectures. For multi-label classification, Read et al. [3] formalized Binary Relevance and One-vs-Rest decomposition strategies alongside label-correlation metrics such as Hamming Loss and Micro/Macro F1. In neural text and code classification, Kim [4] introduced multi-kernel 1D Convolutional Neural Networks (TextCNN) for capturing local n-gram motifs, while Cho et al. [5] proposed Gated Recurrent Units (GRUs) for sequential context. Pretrained Transformer encoders such as BERT [6] and Sentence-BERT/MiniLM [7] revolutionized semantic natural-language representations, though general English transformers face domain shift when applied without pretraining on programming syntax [8]. Our comparative study empirically tests these hypotheses on real Codeforces submissions.
  </p>

  <h2>5. Dataset Description</h2>
  <p>
    The primary dataset is sourced from the public Hugging Face repository <strong><code>MatrixStudio/Codeforces-Python-Submissions</code></strong> (<code>test/0.parquet</code>, 69,040 total rows). To guarantee label validity, only accepted solutions (<code>verdict == "OK"</code>) with non-trivial length (30–15,000 characters) and at least one of the 12 <em>Algorithms &amp; Techniques</em> tags from <code>tags.md</code> are retained, capped at 8 solutions per problem and deduplicated on normalized code. This yields <strong>{eda['total_samples']:,} clean source-code samples</strong> across <strong>1,796 unique Codeforces problems</strong>. To avoid data leakage where multiple accepted submissions for the same problem appear in both training and evaluation, we apply <code>GroupShuffleSplit</code> grouped strictly by <code>prob_id</code> (contestId + index): <strong>6,389 training</strong> (69.6%), <strong>1,337 validation</strong> (14.6%), and <strong>1,459 held-out test</strong> (15.9%) samples, with zero problem overlap across splits.
  </p>
  <p>
    Additionally, to satisfy auxiliary question categorization and duplicate-detection modules in the project architecture, <strong>2,699 real Stack Overflow questions</strong> with <strong>581 verified duplicate links</strong> were ingested via the Stack Exchange API v2.3 (<code>so-api-v1</code>) and evaluated separately in Section 11.3.
  </p>

  <h2>6. Exploratory Data Analysis (EDA)</h2>
  <p>
    We analyzed target tag frequencies, source-code character and token length distributions, vocabulary size, frequent unigrams/bigrams, and multi-label tag co-occurrences across all {eda['total_samples']:,} code samples:
  </p>
  <ul>
    <li><strong>Length Distribution:</strong> Character lengths span {eda['char_len_min']} to {eda['char_len_max']:,} chars (mean {eda['char_len_mean']:.1f}, median {eda['char_len_median']:.0f}, 95th percentile {eda['char_len_p95']:.0f}); token lengths average {eda['token_len_mean']:.1f} tokens (median {eda['token_len_median']:.0f}).</li>
    <li><strong>Vocabulary &amp; Stopwords:</strong> The raw code corpus contains <strong>{eda['vocab_size_raw']:,}</strong> distinct tokens (<strong>{eda['vocab_size_filtered_min3']:,}</strong> with document frequency &ge; 3). Standard Python keywords (<code>for</code>, <code>in</code>, <code>if</code>, <code>def</code>) act as structural stopwords; non-keyword tokens are led by {top_uni_str}. Frequent code bigrams include {top_bi_str}.</li>
    <li><strong>Class Imbalance &amp; Co-occurrence:</strong> Labels are strongly imbalanced—<code>implementation</code> (6,013) and <code>greedy</code> (2,258) dominate, whereas <code>ternary search</code> (13) and <code>meet-in-the-middle</code> (19) are rare. Co-occurrence analysis confirms frequent pairings such as <code>implementation + greedy</code> and <code>greedy + sortings</code>.</li>
  </ul>

  <figure><img src="{fig1}" alt="Tag Distribution"/><figcaption>Figure 1: Frequency distribution of the 12 Algorithms &amp; Techniques tags across 9,185 accepted code samples.</figcaption></figure>
  <figure><img src="{fig2}" alt="Length Histogram"/><figcaption>Figure 2: Source code character and token length distributions with median markers.</figcaption></figure>
  <figure><img src="{fig3}" alt="WordCloud and Top Tokens"/><figcaption>Figure 3: Word cloud and top-12 non-keyword code tokens after comment stripping.</figcaption></figure>
  <figure><img src="{fig4}" alt="Co-occurrence Matrix"/><figcaption>Figure 4: 12&times;12 multi-label algorithm and technique co-occurrence matrix.</figcaption></figure>

  <h2>7. Data Preprocessing</h2>
  <p>
    Standard natural-language preprocessing (lowercasing everything, removing punctuation/operators, aggressive stemming) destroys critical programming semantics. Therefore, our pipeline (<code>nlp/preprocess.py</code>) applies domain-safe normalization:
  </p>
  <ol>
    <li><strong>Comment Stripping without Operator Loss:</strong> Python <code>#</code> comments, C-style <code>/* ... */</code> blocks, and statement-delimited <code>//</code> comments are stripped so models cannot rely on human hints, while preserving Python's integer floor-division operator <code>//</code> (vital in <code>(lo + hi) // 2</code> for binary search).</li>
    <li><strong>Case-Preserving Code Tokenization:</strong> Identifiers and operators (<code>!=</code>, <code>&lt;=</code>, <code>&gt;=</code>, <code>&lt;&lt;</code>, <code>&gt;&gt;</code>, <code>//</code>, <code>+=</code>) are preserved via <code>CODE_TOKEN_PATTERN</code> without lemmatization/stemming that would corrupt identifiers such as <code>bisect_left</code> or <code>heapq</code>.</li>
    <li><strong>Deduplication &amp; Leak-Free Splitting:</strong> Exact normalized duplicates and snippets under 20 characters are removed before problem-grouped splitting.</li>
    <li><strong>Class Imbalance Handling:</strong> Classical linear/tree models apply <code>class_weight="balanced"</code> (or <code>ComplementNB</code>), and PyTorch neural models use clipped inverse-frequency positive weights (<code>pos_weight &isin; [1, 10]</code>) in <code>BCEWithLogitsLoss</code>.</li>
  </ol>

  <h2>8. Feature Engineering</h2>
  <p>We engineered three complementary representation families fitted strictly on the training split:</p>
  <ul>
    <li><strong>TF-IDF Token + Character Subword FeatureUnion (70,000 dims):</strong> Combines word-level token 1–2 n-grams (45,000 features, <code>sublinear_tf=True</code>) capturing multi-token idioms like <code>while lo</code> or <code>// 2</code> with character n-grams inside word boundaries (<code>char_wb</code>, 3–5 chars, 25,000 features) capturing shared prefixes/suffixes (<code>bisect</code>, <code>memo</code>, <code>sort</code>, <code>dp[</code>).</li>
    <li><strong>Indexed Token Sequences (L = 220):</strong> Ordered integer token IDs (vocabulary 12,000) fed into learnable 96-dimensional embeddings for 1D-CNN and BiGRU sequence models.</li>
    <li><strong>Pretrained Transformer Embeddings (384 dims):</strong> Mean-pooled L2-normalized embeddings extracted from the 6-layer <code>sentence-transformers/all-MiniLM-L6-v2</code> Transformer for comparison against sparse lexical representations.</li>
  </ul>

  <h2>9. Model Development</h2>
  <p>We trained and evaluated <strong>10 distinct multi-label models spanning 7 algorithm families</strong> on the identical training, validation, and held-out test partitions:</p>
  <ol>
    <li><strong>Linear Models:</strong> One-vs-Rest Logistic Regression (L2-regularized), One-vs-Rest Linear SVM (<code>LinearSVC</code>), and Binary Relevance SGD (<code>log_loss</code>).</li>
    <li><strong>Probabilistic / Naive Bayes:</strong> One-vs-Rest <code>ComplementNB</code>, tailored for imbalanced sparse text counts.</li>
    <li><strong>Tree-Based:</strong> MultiOutput <code>DecisionTreeClassifier</code> (<code>max_depth=18</code>, balanced).</li>
    <li><strong>Ensemble (Bagging &amp; Boosting):</strong> One-vs-Rest <code>RandomForestClassifier</code> (100 trees) and One-vs-Rest <code>XGBoost</code> (100 histogram trees, depth 5).</li>
    <li><strong>Deep Learning (CNN):</strong> PyTorch <code>TextCNN</code> with parallel 1D convolution filters (kernels 3, 4, 5), global max pooling, and dropout (0.35), trained 8 epochs with AdamW.</li>
    <li><strong>Deep Learning (RNN):</strong> PyTorch Bidirectional <code>GRU</code> (<code>hidden=96</code>) with concatenated mean + max pooling over token states, trained 8 epochs with AdamW.</li>
    <li><strong>Transformer-Based:</strong> Pretrained <code>all-MiniLM-L6-v2</code> Transformer encoder paired with a 2-layer BatchNorm + ReLU + Dropout MLP classification head trained 12 epochs.</li>
  </ol>

  <h2>10. Hyperparameter Tuning</h2>
  <p>
    We performed systematic grid/random search on the validation partition over regularization strength (<code>C</code>), tree depth/learning rate, feature scope (unigram TF-IDF vs. Token+Char FeatureUnion), class weighting, and validation Micro-F1 decision threshold. Table 1 compares untuned defaults (Before) against tuned configurations (After) on the held-out test split for three models:
  </p>
  <table>
    <caption>Table 1: Before vs. After Hyperparameter Tuning Comparison (Held-Out Test Split, N = 1,459)</caption>
    <thead>
      <tr>
        <th>Model &amp; Search Method</th>
        <th>Before (Default)</th>
        <th>Before Micro/Macro F1</th>
        <th>After (Tuned)</th>
        <th>After Micro/Macro F1</th>
        <th>Micro F1 Gain</th>
      </tr>
    </thead>
    <tbody>{tuning_rows}</tbody>
  </table>

  <h2>11. Experimental Results and Evaluation</h2>
  <h3>11.1 Ten-Model Comparison (Algorithms &amp; Techniques from Code)</h3>
  <table>
    <caption>Table 2: Evaluation Metrics Across All 10 Models on Held-Out Code Test Set (N = 1,459, 12 Tags)</caption>
    <thead>
      <tr>
        <th>Model</th><th>Family</th><th>Exact Match Acc.</th><th>Micro P</th><th>Micro R</th><th>Micro F1</th><th>Macro F1</th><th>Hamming Loss</th><th>Micro AUC</th><th>Macro AUC</th>
      </tr>
    </thead>
    <tbody>{model_rows}</tbody>
  </table>

  <figure><img src="{fig5}" alt="10-Model Comparison"/><figcaption>Figure 5: Micro F1, Macro F1, and Micro ROC-AUC across all 10 evaluated models.</figcaption></figure>
  <figure><img src="{fig6}" alt="ROC Curves"/><figcaption>Figure 6: Micro-average multi-label ROC curves across six representative model families.</figcaption></figure>

  <h3>11.2 Per-Tag Breakdown &amp; Confusion Analysis</h3>
  <p>
    Table 3 and Figure 7 show the per-tag test F1 breakdown and aggregated label confusion matrix for the top-performing model (<strong>{html.escape(best_model['model'])}</strong>, Micro F1 = {_pct(best_model['micro_f1'])}). Among deep learning models, <strong>{html.escape(dl_best['model'])}</strong> led at {_pct(dl_best['micro_f1'])} Micro F1 and {dl_best['micro_roc_auc']:.4f} Micro ROC-AUC.
  </p>
  <table>
    <caption>Table 3: Per-Tag F1-Score Breakdown for {html.escape(best_model['model'])}</caption>
    <thead><tr><th>Algorithm / Technique Tag</th><th>Corpus Support</th><th>Held-Out Test F1</th></tr></thead>
    <tbody>{per_tag_rows}</tbody>
  </table>
  <figure><img src="{fig7}" alt="Per-Tag F1 and Confusion Matrix"/><figcaption>Figure 7: Per-tag F1 scores and aggregated binary label confusion matrix (TN, FP, FN, TP).</figcaption></figure>

  {so_section_html}

  <h2>12. Explainability and Interpretation</h2>
  <p>
    To verify that the code classifier learns authentic algorithmic signals rather than dataset artifacts, we extracted global per-tag log-odds weights from the tuned <code>OneVsRestClassifier(LogisticRegression)</code> model (Figure 8) and computed local feature contributions (<em>TF-IDF weight &times; coefficient</em>) on individual test snippets:
  </p>
  <ul>
    <li><strong><code>binary search</code>:</strong> Driven by floor-division <code>//</code> (+4.27), <code>mid</code> (+3.60), <code>b //</code> (+3.12), <code>// if</code> (+3.04), and loop keyword <code>while</code> (+2.74).</li>
    <li><strong><code>dp</code>:</strong> Driven by <code>dp</code> (+4.95), character pattern <code>chr: dp</code> (+2.67), <code>range q</code>, <code>dp i</code>, <code>max</code>, and <code>prev</code>.</li>
    <li><strong><code>bitmasks</code>:</strong> Driven by bitwise operators <code>&amp;</code> (+6.25), <code>&lt;&lt;</code> (+5.71), <code>bin</code> (+3.94), <code>^</code> (+3.31), and <code>&lt;&lt; i</code>.</li>
    <li><strong><code>sortings</code>:</strong> Driven by <code>sort</code> (+7.54), <code>sorted</code> (+3.99), and character n-grams <code>sort(</code> and <code>.sor</code>.</li>
  </ul>
  <figure><img src="{fig8}" alt="XAI Feature Importance"/><figcaption>Figure 8: Global Explainable AI (XAI) log-odds feature weights for four representative algorithm tags.</figcaption></figure>
  {local_xai_html}

  <h2>13. End-to-End Application Description</h2>
  <p>
    We packaged the trained code-only model into a modular full-stack web application using <strong>FastAPI</strong> (<code>backend/main.py</code>), <strong>SQLite</strong> (<code>backend/database.py</code>), and a <strong>React + TypeScript + Vite</strong> frontend styled with the <em>Glassy Lunar</em> dark design system. Users paste raw source code into the <strong>Analyze Code</strong> workspace, which calls <code>POST /api/v1/analyze-code</code>, strips comments without executing submitted code, runs inference via <code>CodeAlgorithmService</code>, and displays predicted tags, top-5 candidate tags, preprocessed tokens, and feedback controls (persisted via <code>POST /api/v1/feedback</code>). The <strong>Overview</strong> dashboard aggregates live indexed statistics, analysis history, and model evaluation metrics from SQLite.
  </p>
  {screenshots_html}

  <h2>14. Discussion</h2>
  <p>
    Three empirical insights emerge from our experiments: (1) <strong>Tree-ensemble methods on Token+Char TF-IDF (Random Forest {_pct(best_model['micro_f1'])} Micro F1 and XGBoost 59.93% Micro F1 / 0.9097 Micro ROC-AUC) achieved the strongest overall performance</strong>, followed closely by <strong>PyTorch 1D-CNN ({_pct(dl_best['micro_f1'])} Micro F1, {_pct(dl_best['macro_f1'])} Macro F1)</strong>, linear baselines (54.98%–55.55%), and the frozen English Transformer <code>all-MiniLM-L6-v2</code> (52.64%). Ensembles capture non-linear combinations of symbolic code idioms (e.g., <code>while</code> + <code>//</code> + <code>mid</code>), whereas English subword tokenizers fragment short programming operators. (2) <strong>Hyperparameter tuning yielded clear gains across all three tuned families</strong>, improving Micro F1 by +{(tuning[0]['after']['micro_f1'] - tuning[0]['before']['micro_f1'])*100:.2f} pp for Logistic Regression, +{(tuning[1]['after']['micro_f1'] - tuning[1]['before']['micro_f1'])*100:.2f} pp for Linear SVM, and +{(tuning[2]['after']['micro_f1'] - tuning[2]['before']['micro_f1'])*100:.2f} pp for XGBoost—with even larger Macro F1 gains (+8.6% to +13.2% absolute) from class balancing and threshold calibration. (3) <strong>Limitations:</strong> Code training samples are Python-only, rare classes (<code>ternary search</code> with 13 samples, <code>meet-in-the-middle</code> with 19, <code>divide and conquer</code> with 33) exhibit 0% per-tag F1 in the top tree ensemble due to sparsity, and surface n-grams do not model Abstract Syntax Tree (AST) control-flow graphs.
  </p>

  <h2>15. Conclusion and Future Work</h2>
  <p>
    CodeQuery Intelligence demonstrates a complete, leakage-free, and empirically verified NLP workflow for predicting multi-label algorithmic techniques directly from source code. Across 10 models from 7 families evaluated on 1,459 unseen test solutions, <strong>{html.escape(best_model['model'])}</strong> achieved the highest Micro F1 ({_pct(best_model['micro_f1'])}), <strong>XGBoost (OvR)</strong> achieved the highest Micro ROC-AUC (0.9097) and Exact Match Accuracy (28.38%), and <strong>{html.escape(dl_best['model'])}</strong> achieved the highest Macro F1 ({_pct(dl_best['macro_f1'])}). Future work includes expanding training corpora to C++ and Java solutions, fine-tuning code-pretrained transformers such as <code>CodeBERT</code> / <code>GraphCodeBERT</code>, and incorporating AST control-flow features to better distinguish structurally similar <code>greedy</code> and <code>dp</code> implementations.
  </p>

  <h2>16. References</h2>
  <ol style="font-size:9.2pt;">
    <li>A. Hindle, E. T. Barr, Z. Su, M. Gabel, and P. Devanbu, "On the naturalness of software," in <em>Proc. ICSE</em>, 2012, pp. 837–847.</li>
    <li>M. Allamanis, E. T. Barr, P. Devanbu, and C. Sutton, "A survey of machine learning for big code and naturalness," <em>ACM Computing Surveys</em>, vol. 51, no. 4, pp. 1–37, 2018.</li>
    <li>J. Read, B. Pfahringer, G. Holmes, and E. Frank, "Classifier chains for multi-label classification," <em>Machine Learning</em>, vol. 85, no. 3, pp. 333–359, 2011.</li>
    <li>Y. Kim, "Convolutional neural networks for sentence classification," in <em>Proc. EMNLP</em>, 2014, pp. 1746–1751.</li>
    <li>K. Cho et al., "Learning phrase representations using RNN encoder-decoder for statistical machine translation," in <em>Proc. EMNLP</em>, 2014, pp. 1724–1734.</li>
    <li>J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in <em>Proc. NAACL-HLT</em>, 2019, pp. 4171–4186.</li>
    <li>N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in <em>Proc. EMNLP-IJCNLP</em>, 2019, pp. 3982–3992.</li>
    <li>Z. Feng et al., "CodeBERT: A pre-trained model for programming and natural languages," in <em>Findings of EMNLP</em>, 2020, pp. 1536–1547.</li>
    <li>F. Pedregosa et al., "Scikit-learn: Machine learning in Python," <em>JMLR</em>, vol. 12, pp. 2825–2830, 2011.</li>
    <li>T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in <em>Proc. KDD</em>, 2016, pp. 785–794.</li>
    <li>MatrixStudio, "Codeforces-Python-Submissions," Hugging Face Datasets. Available: https://huggingface.co/datasets/MatrixStudio/Codeforces-Python-Submissions</li>
  </ol>

  <h2>17. Appendix</h2>
  <p><strong>A. Automated Software Verification:</strong> All core modules were verified via automated tests: <code>.venv/bin/pytest -v</code> passed <strong>19 / 19</strong> backend and NLP tests (preprocessing, comment stripping, group-aware splitting, API validation, and live inference), and <code>npm test</code> passed <strong>3 / 3</strong> Vitest frontend component tests.</p>
  <p><strong>B. Key Repository Modules:</strong></p>
  <ul style="font-size:9.2pt;">
    <li><code>nlp/preprocess.py</code> &mdash; HTML stripping and comment-stripping code preprocessor.</li>
    <li><code>nlp/data/code_submissions_pipeline.py</code> &mdash; Leak-free Codeforces code ingestion &amp; <code>GroupShuffleSplit</code>.</li>
    <li><code>nlp/classification/train_code_tags.py</code> &amp; <code>scripts/generate_report_experiments.py</code> &mdash; Model training, tuning, ROC/CM, and XAI evaluation.</li>
    <li><code>backend/main.py</code>, <code>backend/services.py</code>, <code>backend/database.py</code> &mdash; FastAPI REST API and SQLite persistence.</li>
    <li><code>frontend/src/</code> &mdash; React + TypeScript + Vite Glassy Lunar UI.</li>
  </ul>
</main>
</body>
</html>
"""


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    html_str = build_html(data)
    HTML_OUT.write_text(html_str, encoding="utf-8")
    print("Wrote", HTML_OUT)

    subprocess.run(
        [
            BRAVE_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_OUT}",
            f"file://{HTML_OUT}",
        ],
        check=True,
    )
    print("Generated PDF:", PDF_OUT, "size:", PDF_OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
