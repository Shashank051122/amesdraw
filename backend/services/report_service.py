"""Standalone HTML report generator using Jinja2 (no Flask dependency)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape


class ReportService:
    """Renders downloadable standalone HTML screening reports."""

    def __init__(self, templates_dir: Path) -> None:
        self._env = Environment(
            loader=FileSystemLoader(str(templates_dir)),
            autoescape=select_autoescape(["html", "xml"]),
        )

    def render_html(
        self,
        prediction: dict[str, Any],
        explanation: str = "",
    ) -> str:
        """Render a self-contained HTML report from prediction data and optional AI text."""
        template = self._env.get_template("report.html")
        mode_labels = {
            "trained_gnn_per_strain": "Trained GNN (16-task per-strain)",
            "trained_gnn_overall": "Trained GNN (overall) + heuristic per-strain view",
            "rule_based": "Rule-based heuristic",
        }
        mode_raw = str(prediction.get("mode", "rule_based"))
        overall = prediction.get("overall", {})
        prob_pct = round(float(overall.get("p", 0.0)) * 100)
        return template.render(
            generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            smiles=prediction.get("smiles", ""),
            mode_label=mode_labels.get(mode_raw, mode_raw),
            verdict="Likely mutagenic (POSITIVE)" if overall.get("positive") else "Likely not mutagenic (NEGATIVE)",
            is_positive=bool(overall.get("positive")),
            overall_pct=prob_pct,
            in_domain=bool(prediction.get("in_domain", True)),
            warnings=prediction.get("warnings", []),
            descriptors=prediction.get("descriptors", {}),
            tasks=prediction.get("tasks", []),
            alerts=prediction.get("alerts", []),
            svg=prediction.get("svg", ""),
            explanation=explanation.strip(),
        )
