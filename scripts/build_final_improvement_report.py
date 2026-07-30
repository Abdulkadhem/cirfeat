#!/usr/bin/env python
"""Build the portable technical report for the final CIR-Feat improvement run."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


def source(source_id: str, label: str, path: str) -> dict[str, object]:
    reader = "read_json_auto" if path.endswith(".json") else "read_csv_auto"
    return {
        "id": source_id,
        "label": label,
        "path": path,
        "query": {
            "engine": "duckdb",
            "language": "sql",
            "sql": f"SELECT * FROM {reader}('{path}')",
            "description": f"Loads the reviewed local source: {label}.",
            "tables_used": [path],
            "filters": ["Final verified Vast.ai session snapshot"],
        },
    }


def record(frame: pd.DataFrame, scope: str, comparison: str, metric: str) -> dict:
    row = frame[
        frame["scope"].eq(scope)
        & frame["comparison"].eq(comparison)
        & frame["metric"].eq(metric)
    ]
    if len(row) != 1:
        raise ValueError((scope, comparison, metric, len(row)))
    return row.iloc[0].to_dict()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/improvement_report_20260727/artifact.json"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    data_root = root / "reports/improvement_report_20260727/data"

    comparisons = pd.read_csv(data_root / "comparison_summary.csv")
    corruptions = pd.read_csv(data_root / "corruption_summary.csv")
    severities = pd.read_csv(data_root / "severity_summary.csv")
    sequences = pd.read_csv(data_root / "sequence_summary.csv")
    seeds = pd.read_csv(data_root / "seed_effects.csv")
    latency = pd.read_csv(data_root / "latency_summary.csv")
    summary = json.loads((data_root / "summary.json").read_text(encoding="utf-8"))

    fixed = record(
        comparisons, "All corrupted", "Fixed 3-seed mean vs XFeat", "auc10"
    )
    adaptive = record(comparisons, "All corrupted", "Adaptive vs XFeat", "auc10")
    adaptive_ir = record(
        comparisons, "All corrupted", "Adaptive vs XFeat", "inlier_ratio_gt"
    )
    adaptive_rep = record(
        comparisons, "All corrupted", "Adaptive vs XFeat", "repeatability"
    )
    clean_adaptive = record(comparisons, "Clean", "Adaptive vs XFeat", "auc10")
    severity5 = record(comparisons, "Severity 5", "Adaptive vs XFeat", "auc10")

    corruption_rows = []
    for row in corruptions[corruptions["corruption"].ne("clean")].itertuples():
        label = str(row.corruption).replace("_", " ").replace("+", " + ")
        corruption_rows.extend(
            [
                {
                    "corruption": label,
                    "model": "Fixed 3-seed mean",
                    "delta_auc10": float(row.fixed_delta),
                    "xfeat_auc10": float(row.xfeat_auc10),
                    "candidate_auc10": float(row.fixed_auc10),
                    "adaptive_vs_fixed": float(row.adaptive_vs_fixed),
                },
                {
                    "corruption": label,
                    "model": "Adaptive",
                    "delta_auc10": float(row.adaptive_delta),
                    "xfeat_auc10": float(row.xfeat_auc10),
                    "candidate_auc10": float(row.adaptive_auc10),
                    "adaptive_vs_fixed": float(row.adaptive_vs_fixed),
                },
            ]
        )

    severity_rows = []
    for row in severities.itertuples():
        severity_rows.extend(
            [
                {
                    "severity": f"Severity {int(row.severity)}",
                    "severity_order": int(row.severity),
                    "model": "Fixed 3-seed mean",
                    "delta_auc10": float(row.fixed_delta),
                    "xfeat_auc10": float(row.xfeat_auc10),
                    "candidate_auc10": float(row.fixed_auc10),
                },
                {
                    "severity": f"Severity {int(row.severity)}",
                    "severity_order": int(row.severity),
                    "model": "Adaptive",
                    "delta_auc10": float(row.adaptive_delta),
                    "xfeat_auc10": float(row.xfeat_auc10),
                    "candidate_auc10": float(row.adaptive_auc10),
                },
            ]
        )

    comparison_table = comparisons[
        comparisons["scope"].eq("All corrupted")
    ][
        [
            "comparison",
            "metric",
            "reference_mean",
            "candidate_mean",
            "absolute_delta",
            "relative_delta_pct",
            "ci95_low",
            "ci95_high",
        ]
    ].copy()
    comparison_table["metric"] = comparison_table["metric"].replace(
        {
            "auc10": "AUC@10",
            "inlier_ratio_gt": "GT inlier ratio",
            "repeatability": "Repeatability",
        }
    )

    seed_table = seeds.copy()
    seed_table["training_budget"] = seed_table["evidence_scope"].map(
        {
            "Full profile, 20-epoch checkpoints": "20 epochs; full profile",
            "Full-gate only, time-budgeted 10-epoch checkpoints": (
                "10 epochs; severity-5 singles only"
            ),
        }
    )

    latency_table = latency.copy()
    latency_table["speed_retention_pct"] = (
        100.0 * latency_table["relative_speed_vs_xfeat"]
    )

    coverage = [
        {
            "issue": "Two additional seeds",
            "status": "Partial",
            "evidence": (
                "Seeds 3 and 4 trained and evaluated, but only for 10 epochs and "
                "the full-gate severity-5 subset."
            ),
        },
        {
            "issue": "Modern deep baselines",
            "status": "Incomplete",
            "evidence": "The verified full comparison contains XFeat as the deep baseline.",
        },
        {
            "issue": "External benchmark",
            "status": "Partial",
            "evidence": (
                "Full HPatches/HPatches-LQ protocol completed; no second independent "
                "large external dataset was completed."
            ),
        },
        {
            "issue": "All single and compound severities",
            "status": "Complete",
            "evidence": (
                "76 conditions, 44,080 paired rows per method, 10 singles and "
                "5 compounds at severities 1-5."
            ),
        },
        {
            "issue": "Adaptive calibration",
            "status": "Complete",
            "evidence": (
                "800-step calibrator with 2,097 trainable parameters, evaluated "
                "over the complete 44,080-row profile."
            ),
        },
    ]

    source_defs = [
        source(
            "paired_comparisons",
            "Paired sequence-clustered comparison summary",
            "reports/improvement_report_20260727/data/comparison_summary.csv",
        ),
        source(
            "corruption_breakdown",
            "Corruption-level AUC@10 summary",
            "reports/improvement_report_20260727/data/corruption_summary.csv",
        ),
        source(
            "severity_breakdown",
            "Severity-level AUC@10 summary",
            "reports/improvement_report_20260727/data/severity_summary.csv",
        ),
        source(
            "sequence_breakdown",
            "Sequence-level paired AUC@10 summary",
            "reports/improvement_report_20260727/data/sequence_summary.csv",
        ),
        source(
            "seed_evidence",
            "Training-seed sensitivity summary",
            "reports/improvement_report_20260727/data/seed_effects.csv",
        ),
        source(
            "latency_evidence",
            "Measured target-image latency summary",
            "reports/improvement_report_20260727/data/latency_summary.csv",
        ),
        source(
            "full_validation",
            "Full-profile validation manifest",
            "outputs/vast_session_20260728/extracted/outputs/"
            "vast_full_calibrated_v2_20260728/analysis/validation.json",
        ),
        source(
            "adaptive_validation",
            "Adaptive full-profile validation manifest",
            "outputs/vast_session_20260728/extracted/outputs/"
            "vast_adaptive_full_sprint_20260728/analysis/validation.json",
        ),
        source(
            "adaptive_training",
            "Adaptive calibrator training manifest",
            "outputs/vast_session_20260728/extracted/outputs/"
            "vast_adaptive_calibration_20260728/training/manifest.json",
        ),
    ]

    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    title = "تقرير نتيجة تحسين CIR-Feat بعد الجولة النهائية"
    cards = [
        {
            "id": "adaptive_delta",
            "description": (
                "التغير المقترن على جميع صفوف التدهور؛ فاصل الثقة يعبر الصفر."
            ),
            "dataset": "headline",
            "sourceId": "paired_comparisons",
            "metrics": [
                {
                    "label": "Adaptive ΔAUC@10",
                    "field": "adaptive_delta",
                    "format": "number",
                    "signed": True,
                },
                {
                    "label": "CI95 low",
                    "field": "adaptive_ci_low",
                    "format": "number",
                },
                {
                    "label": "CI95 high",
                    "field": "adaptive_ci_high",
                    "format": "number",
                },
            ],
        },
        {
            "id": "severity5_delta",
            "description": "أوضح مكسب إجمالي ظهر عند أعلى شدة.",
            "dataset": "headline",
            "sourceId": "paired_comparisons",
            "metrics": [
                {
                    "label": "Severity-5 ΔAUC@10",
                    "field": "severity5_delta",
                    "format": "number",
                    "signed": True,
                }
            ],
        },
        {
            "id": "condition_wins",
            "description": "عدد أنواع التدهور التي تفوق فيها Adaptive على XFeat.",
            "dataset": "headline",
            "sourceId": "corruption_breakdown",
            "metrics": [
                {
                    "label": "Positive corruptions",
                    "field": "positive_corruptions",
                    "format": "number",
                    "unit": "of 15",
                }
            ],
        },
        {
            "id": "speed_retention",
            "description": "نسبة سرعة Adaptive إلى سرعة XFeat من وسيط target_ms.",
            "dataset": "headline",
            "sourceId": "latency_evidence",
            "metrics": [
                {
                    "label": "Adaptive speed retained",
                    "field": "adaptive_speed_retention",
                    "format": "percent",
                }
            ],
        },
    ]

    charts = [
        {
            "id": "corruption_delta",
            "title": "AUC@10 change by corruption",
            "subtitle": (
                "Paired mean over all five severities; positive values favor the "
                "CIR-Feat variant over XFeat."
            ),
            "type": "bar",
            "dataset": "corruption_long",
            "sourceId": "corruption_breakdown",
            "encodings": {
                "x": {
                    "field": "corruption",
                    "type": "nominal",
                    "label": "Corruption",
                },
                "y": {
                    "field": "delta_auc10",
                    "type": "quantitative",
                    "label": "ΔAUC@10",
                    "format": "number",
                },
                "color": {
                    "field": "model",
                    "type": "nominal",
                    "label": "Variant",
                },
                "tooltip": [
                    {
                        "field": "xfeat_auc10",
                        "type": "quantitative",
                        "label": "XFeat AUC@10",
                        "format": "number",
                    },
                    {
                        "field": "candidate_auc10",
                        "type": "quantitative",
                        "label": "Candidate AUC@10",
                        "format": "number",
                    },
                ],
            },
            "layout": "full",
        },
        {
            "id": "severity_delta",
            "title": "AUC@10 change by corruption severity",
            "subtitle": (
                "Grouped discrete comparison across 15 corruption types; positive "
                "values favor the CIR-Feat variant."
            ),
            "type": "bar",
            "dataset": "severity_long",
            "sourceId": "severity_breakdown",
            "encodings": {
                "x": {
                    "field": "severity",
                    "type": "ordinal",
                    "label": "Severity",
                },
                "y": {
                    "field": "delta_auc10",
                    "type": "quantitative",
                    "label": "ΔAUC@10",
                    "format": "number",
                },
                "color": {
                    "field": "model",
                    "type": "nominal",
                    "label": "Variant",
                },
                "tooltip": [
                    {
                        "field": "xfeat_auc10",
                        "type": "quantitative",
                        "label": "XFeat AUC@10",
                        "format": "number",
                    },
                    {
                        "field": "candidate_auc10",
                        "type": "quantitative",
                        "label": "Candidate AUC@10",
                        "format": "number",
                    },
                ],
            },
            "layout": "full",
        },
        {
            "id": "sequence_scatter",
            "title": "Adaptive and XFeat AUC@10 by HPatches sequence",
            "subtitle": (
                "116 sequences and 375 corrupted observations per sequence; "
                "the diagonal represents equal performance."
            ),
            "type": "scatter",
            "dataset": "sequence",
            "sourceId": "sequence_breakdown",
            "encodings": {
                "x": {
                    "field": "xfeat_auc10",
                    "type": "quantitative",
                    "label": "XFeat AUC@10",
                    "format": "number",
                },
                "y": {
                    "field": "adaptive_auc10",
                    "type": "quantitative",
                    "label": "Adaptive AUC@10",
                    "format": "number",
                },
                "color": {
                    "field": "sequence_type",
                    "type": "nominal",
                    "label": "Sequence type",
                },
                "tooltip": [
                    {
                        "field": "sequence",
                        "type": "nominal",
                        "label": "Sequence",
                    },
                    {
                        "field": "adaptive_delta",
                        "type": "quantitative",
                        "label": "Adaptive ΔAUC@10",
                        "format": "number",
                    },
                    {
                        "field": "observations",
                        "type": "quantitative",
                        "label": "Observations",
                        "format": "number",
                    },
                ],
            },
            "layout": "full",
        },
    ]

    tables = [
        {
            "id": "comparison_table",
            "title": "Overall paired metric effects",
            "subtitle": (
                "95% intervals cluster the paired differences by 116 HPatches sequences."
            ),
            "dataset": "comparison_table",
            "sourceId": "paired_comparisons",
            "defaultSort": {"field": "metric", "direction": "asc"},
            "columns": [
                {"field": "comparison", "label": "Comparison", "type": "text"},
                {"field": "metric", "label": "Metric", "type": "text"},
                {
                    "field": "reference_mean",
                    "label": "Reference",
                    "format": "number",
                },
                {
                    "field": "candidate_mean",
                    "label": "Candidate",
                    "format": "number",
                },
                {
                    "field": "absolute_delta",
                    "label": "Absolute Δ",
                    "format": "number",
                    "movement": True,
                },
                {
                    "field": "relative_delta_pct",
                    "label": "Relative Δ (%)",
                    "format": "number",
                    "movement": True,
                },
                {"field": "ci95_low", "label": "CI low", "format": "number"},
                {"field": "ci95_high", "label": "CI high", "format": "number"},
            ],
        },
        {
            "id": "seed_table",
            "title": "Training-seed sensitivity",
            "subtitle": (
                "Seeds 3-4 are a separate, time-budgeted sensitivity check and are "
                "not pooled with the complete seeds 0-2."
            ),
            "dataset": "seed_table",
            "sourceId": "seed_evidence",
            "defaultSort": {"field": "seed", "direction": "asc"},
            "columns": [
                {"field": "seed", "label": "Seed", "type": "text"},
                {
                    "field": "training_budget",
                    "label": "Budget / scope",
                    "type": "text",
                },
                {
                    "field": "delta_auc10",
                    "label": "ΔAUC@10",
                    "format": "number",
                    "movement": True,
                },
                {"field": "ci95_low", "label": "CI low", "format": "number"},
                {"field": "ci95_high", "label": "CI high", "format": "number"},
                {"field": "n_rows", "label": "Rows", "format": "number"},
            ],
        },
        {
            "id": "latency_table",
            "title": "Measured target-image latency",
            "subtitle": (
                "Median and mean milliseconds from the paired full-profile evaluation."
            ),
            "dataset": "latency_table",
            "sourceId": "latency_evidence",
            "defaultSort": {"field": "median_target_ms", "direction": "asc"},
            "columns": [
                {"field": "model", "label": "Model", "type": "text"},
                {
                    "field": "median_target_ms",
                    "label": "Median ms",
                    "format": "number",
                },
                {
                    "field": "mean_target_ms",
                    "label": "Mean ms",
                    "format": "number",
                },
                {
                    "field": "speed_retention_pct",
                    "label": "Speed retained (%)",
                    "format": "number",
                },
            ],
        },
        {
            "id": "coverage_table",
            "title": "Status of the five requested evidence gaps",
            "subtitle": "Completion status after the verified final Vast.ai session.",
            "dataset": "coverage",
            "sourceId": "full_validation",
            "defaultSort": {"field": "status", "direction": "asc"},
            "columns": [
                {"field": "issue", "label": "Evidence item", "type": "text"},
                {"field": "status", "label": "Status", "type": "text"},
                {"field": "evidence", "label": "Verified scope", "type": "text"},
            ],
        },
    ]

    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": title,
            "description": (
                "تقرير تقني نهائي لقياس أثر CIR-Feat والمعايرة التكيفية مقابل XFeat."
            ),
            "generatedAt": generated_at,
            "cards": cards,
            "charts": charts,
            "tables": tables,
            "sources": source_defs,
            "blocks": [
                {"id": "title", "type": "markdown", "body": f"# {title}"},
                {
                    "id": "summary",
                    "type": "markdown",
                    "sourceId": "paired_comparisons",
                    "body": (
                        "## المعايرة التكيفية أنقذت المتوسط، لكنها لم تثبت تفوقًا عامًا\n\n"
                        f"على **43,500** مشاهدة متدهورة مقترنة، رفع Adaptive متوسط "
                        f"AUC@10 بمقدار **{adaptive['absolute_delta']:+.6f}** "
                        f"({adaptive['relative_delta_pct']:+.3f}% نسبيًا) مقابل XFeat، "
                        f"لكن فاصل الثقة 95% **[{adaptive['ci95_low']:+.6f}, "
                        f"{adaptive['ci95_high']:+.6f}]** يعبر الصفر. بالمقابل، كان "
                        f"متوسط النموذج الثابت عبر ثلاث بذور "
                        f"**{fixed['absolute_delta']:+.6f}**. النتيجة الصالحة علميًا "
                        "هي إشارة تحسن موجهة لبعض الظروف، لا تفوق شامل محسوم."
                    ),
                },
                {
                    "id": "metrics",
                    "type": "metric-strip",
                    "cardIds": [
                        "adaptive_delta",
                        "severity5_delta",
                        "condition_wins",
                        "speed_retention",
                    ],
                },
                {
                    "id": "where_it_worked",
                    "type": "markdown",
                    "sourceId": "corruption_breakdown",
                    "body": (
                        "## المكسب يتركز في الإضاءة الضعيفة والضوضاء والشدة الخامسة\n\n"
                        "تفوق Adaptive على XFeat في **7 من 15** نوع تدهور، وكان أكبر "
                        "المكاسب في low-light + Gaussian noise، ثم low-light، ثم "
                        "motion blur. تحسنت **39 من 75** خلية (نوع × شدة). هذا التوزع "
                        "يدعم صياغة مساهمة انتقائية تحت التدهور الشديد، وليس ادعاء "
                        "robustness مطلق."
                    ),
                },
                {
                    "id": "corruption_chart_block",
                    "type": "chart",
                    "chartId": "corruption_delta",
                    "layout": "full",
                },
                {
                    "id": "severity_text",
                    "type": "markdown",
                    "sourceId": "severity_breakdown",
                    "body": (
                        "## التحسن الأوضح ظهر عند الشدة 5\n\n"
                        f"بلغ مكسب Adaptive عند الشدة الخامسة "
                        f"**{severity5['absolute_delta']:+.6f} AUC@10**، بينما تراجع "
                        "عند الشدتين 2 و4. لذلك لا توجد علاقة رتيبة كاملة مع الشدة، "
                        "لكن أعلى شدة هي أكثر نقطة إيجابية في المتوسط."
                    ),
                },
                {
                    "id": "severity_chart_block",
                    "type": "chart",
                    "chartId": "severity_delta",
                    "layout": "full",
                },
                {
                    "id": "metric_tradeoff",
                    "type": "markdown",
                    "sourceId": "paired_comparisons",
                    "body": (
                        "## مكسب الخطأ الهندسي يقابله تراجع صغير في المطابقات\n\n"
                        f"مع تحسن AUC@10 الطفيف، انخفض GT inlier ratio بمقدار "
                        f"**{adaptive_ir['absolute_delta']:+.6f}** "
                        f"(CI95 [{adaptive_ir['ci95_low']:+.6f}, "
                        f"{adaptive_ir['ci95_high']:+.6f}])، وانخفضت repeatability "
                        f"بمقدار **{adaptive_rep['absolute_delta']:+.6f}** "
                        f"(CI95 [{adaptive_rep['ci95_low']:+.6f}, "
                        f"{adaptive_rep['ci95_high']:+.6f}]). كلا الفاصلين سلبيان؛ "
                        "أي أن التحسين ليس Pareto-superior عبر المقاييس."
                    ),
                },
                {
                    "id": "comparison_table_block",
                    "type": "table",
                    "tableId": "comparison_table",
                    "layout": "full",
                },
                {
                    "id": "sequence_text",
                    "type": "markdown",
                    "body": (
                        "## الأثر غير متجانس بين تسلسلات HPatches\n\n"
                        "التحليل الإحصائي يعامل التسلسل كوحدة تجميع كي لا تُحتسب "
                        "صفوف التدهور المشتقة من الصورة نفسها كمشاهدات مستقلة. الانتشار "
                        "حول خط التعادل يفسر عبور فاصل الثقة للصفر."
                    ),
                },
                {
                    "id": "sequence_chart_block",
                    "type": "chart",
                    "chartId": "sequence_scatter",
                    "layout": "full",
                },
                {
                    "id": "clean_and_latency",
                    "type": "markdown",
                    "sourceId": "paired_comparisons",
                    "body": (
                        "## الأداء النظيف ضمن حد التحمل، لكن الكفاءة ليست\n\n"
                        f"على clean انخفض Adaptive بمقدار "
                        f"**{clean_adaptive['absolute_delta']:+.6f} AUC@10** "
                        f"({clean_adaptive['relative_delta_pct']:+.3f}% نسبيًا)، وهو "
                        "ضمن شرط عدم تجاوز تراجع 1%، مع فاصل ثقة يعبر الصفر. لكن "
                        "شرط الاحتفاظ بـ85% من سرعة XFeat لم يتحقق للنموذج التكيفي."
                    ),
                },
                {
                    "id": "latency_table_block",
                    "type": "table",
                    "tableId": "latency_table",
                    "layout": "full",
                },
                {
                    "id": "model_spec",
                    "type": "markdown",
                    "sourceId": "adaptive_training",
                    "body": (
                        "## مواصفة التحسين التكيفي\n\n"
                        f"دُرّبت معايرة تكيفية لمدة "
                        f"**{summary['adaptive_calibrator']['steps']} خطوة** وبعدد "
                        f"**{summary['adaptive_calibrator']['trainable_parameters']:,} "
                        "معلمة قابلة للتدريب**. نجح تقييمها الكامل على 44,080 صفًا "
                        "مقترنًا عبر 76 شرطًا. هذه الوحدة خفيفة من حيث المعلمات، لكن "
                        "تنفيذها الحالي يضاعف زمن الاستدلال تقريبًا."
                    ),
                },
                {
                    "id": "seed_text",
                    "type": "markdown",
                    "sourceId": "seed_evidence",
                    "body": (
                        "## حساسية التدريب ما زالت واضحة\n\n"
                        "البذور الكاملة 0-2 لم تُظهر مكسبًا متوسطًا موجبًا على كامل "
                        "التدهورات. البذرة 3 كانت موجبة ضمن اختبار full-gate، والبذرة "
                        "4 شبه محايدة، لكن فواصل الثقة تعبر الصفر، كما أن ميزانيتهما "
                        "10 عصور فقط؛ لذا تبقيان دليل حساسية ولا تُدمجان مع النتيجة "
                        "الرئيسية."
                    ),
                },
                {
                    "id": "seed_table_block",
                    "type": "table",
                    "tableId": "seed_table",
                    "layout": "full",
                },
                {
                    "id": "scope",
                    "type": "markdown",
                    "sourceId": "full_validation",
                    "body": (
                        "## نطاق البيانات وتعريف المقياس\n\n"
                        "**السكان:** 116 تسلسل HPatches و580 زوج صورة. **الشروط:** "
                        "clean، عشرة تدهورات مفردة، وخمسة مركبة، وكل تدهور عند الشدات "
                        "1-5. **المقياس الأولي:** AUC@10 المحسوب كمتوسط "
                        "`clip(1 - corner_error/10, 0, 1)`. **خط الأساس:** XFeat "
                        "بالإعدادات نفسها للمفاتيح والمطابقة وMAGSAC. جميع المقارنات "
                        "مقترنة على مفاتيح الزوج والتدهور والشدة."
                    ),
                },
                {
                    "id": "method",
                    "type": "markdown",
                    "body": (
                        "## المنهجية وعدم اليقين\n\n"
                        "حُسب الفرق لكل صف مقترن، ثم جُمعت الفروق داخل كل تسلسل. "
                        "فواصل الثقة 95% ناتجة من 10,000 إعادة bootstrap للتسلسلات، "
                        "وبذلك لا تُعامل المشتقات المتعددة للتسلسل نفسه كعينات مستقلة. "
                        "تفصيل التدهورات وصفي استكشافي ولم تُطبق عليه مصححات تعدد "
                        "المقارنات."
                    ),
                },
                {
                    "id": "coverage_text",
                    "type": "markdown",
                    "body": (
                        "## ما اكتمل من فجوات الأدلة الخمس\n\n"
                        "اكتمل البروتوكول الكامل للتدهورات المركبة والمعايرة التكيفية. "
                        "أما البذرتان الإضافيتان فميزانيتهما محدودة، ولا يزال غياب "
                        "baselines عميقة متعددة وbenchmark خارجي ثانٍ يمنع ادعاء Q1 "
                        "واسع أو SOTA."
                    ),
                },
                {
                    "id": "coverage_table_block",
                    "type": "table",
                    "tableId": "coverage_table",
                    "layout": "full",
                },
                {
                    "id": "limitations",
                    "type": "markdown",
                    "body": (
                        "## القيود والاستنتاج العلمي\n\n"
                        "- التحسن الكلي لـAdaptive صغير وفاصل ثقته يعبر الصفر.\n"
                        "- تحسن AUC@10 ترافق مع تراجع صغير لكنه ثابت في inlier ratio "
                        "وrepeatability.\n"
                        "- كلفة الاستدلال الحالية مرتفعة، فلا يوجد تفوق Pareto.\n"
                        "- HPatches مسطح، والتدهورات اصطناعية؛ النقل إلى SLAM أو مشاهد "
                        "ثلاثية الأبعاد غير مثبت.\n"
                        "- التحليلات الفرعية حسب التدهور استكشافية."
                    ),
                },
                {
                    "id": "recommendation",
                    "type": "markdown",
                    "body": (
                        "## التوصية للورقة\n\n"
                        "استخدم النتيجة بوصفها **تحسنًا انتقائيًا عند التدهور الشديد "
                        "والإضاءة الضعيفة**، وليس تفوقًا عامًا. قبل إرسال Q1، الأولوية "
                        "هي: (1) إضافة SuperPoint وALIKED أو DeDoDe على البروتوكول نفسه، "
                        "(2) benchmark خارجي ثانٍ، (3) تحسين مسار الاستدلال التكيفي، "
                        "(4) تشغيل ثلاث بذور كاملة للنسخة التكيفية إن أمكن."
                    ),
                },
                {
                    "id": "questions",
                    "type": "markdown",
                    "body": (
                        "## أسئلة المتابعة\n\n"
                        "هل يمكن تشغيل المعاير فقط عند اكتشاف تدهور شديد؟ وهل تحافظ "
                        "بوابة انتقائية على مكسب الشدة 5 من دون خفض repeatability أو "
                        "مضاعفة latency؟ وهل تنتقل الإشارة إلى MegaDepth أو Aachen "
                        "Day-Night؟"
                    ),
                },
            ],
        },
        "snapshot": {
            "version": 1,
            "generatedAt": generated_at,
            "status": "ready",
            "datasets": {
                "headline": [
                    {
                        "adaptive_delta": float(adaptive["absolute_delta"]),
                        "adaptive_ci_low": float(adaptive["ci95_low"]),
                        "adaptive_ci_high": float(adaptive["ci95_high"]),
                        "severity5_delta": float(severity5["absolute_delta"]),
                        "positive_corruptions": int(
                            summary["condition_counts"][
                                "adaptive_positive_corruptions"
                            ]
                        ),
                        "adaptive_speed_retention": float(
                            latency.loc[
                                latency["model"].eq("Adaptive CIR-Feat"),
                                "relative_speed_vs_xfeat",
                            ].iloc[0]
                        ),
                    }
                ],
                "corruption_long": corruption_rows,
                "severity_long": severity_rows,
                "sequence": sequences.to_dict(orient="records"),
                "comparison_table": comparison_table.to_dict(orient="records"),
                "seed_table": seed_table[
                    [
                        "seed",
                        "training_budget",
                        "delta_auc10",
                        "ci95_low",
                        "ci95_high",
                        "n_rows",
                    ]
                ].to_dict(orient="records"),
                "latency_table": latency_table[
                    [
                        "model",
                        "median_target_ms",
                        "mean_target_ms",
                        "speed_retention_pct",
                    ]
                ].to_dict(orient="records"),
                "coverage": coverage,
            },
        },
        "sources": source_defs,
        "package_info": {
            "root": "cirfeat-final-improvement-report",
            "manifestPath": "reports/improvement_report_20260727/artifact.json",
            "snapshotPath": "reports/improvement_report_20260727/artifact.json",
        },
    }
    output = (root / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
