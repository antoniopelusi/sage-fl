# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)
from svglib.svglib import svg2rlg

_METRIC_ORDER = [
    (
        "Fidelity",
        [
            "fidelity_tvd_",
            "fidelity_correlation_",
        ],
    ),
    (
        "Utility",
        [
            "utility_",
        ],
    ),
    (
        "Privacy",
        [
            "privacy_dcr_",
            "privacy_qi_",
            "privacy_mia_",
        ],
    ),
]


def run(ctx):
    """
    Build and save the consolidated results report as a PDF.

    Creates an A4 document with 36 pt margins, fills its story with the title and the metric
    plots, and writes it to ctx.output_file.
    """
    print("===========================| PDF started...\n")

    doc = SimpleDocTemplate(
        str(ctx.output_file),
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = _create_styles()
    story = []

    _build_title(story, styles)
    _build_metrics(ctx, story, styles)

    doc.build(story)

    print(f"  {'saved':<16}: {ctx.output_file.name}")
    print("\n===========================| PDF completed.")


def _create_styles():
    """
    Create and return the paragraph styles of the PDF report.

    Derives the title, section header (h1), and plot header (h2) styles from the ReportLab
    sample stylesheet and returns them in a dict keyed by those names.
    """
    base = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=28,
        spaceAfter=14,
        alignment=0,
    )

    h1_style = ParagraphStyle(
        "ReportH1",
        parent=base["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True,
    )

    h2_style = ParagraphStyle(
        "ReportH2",
        parent=base["Heading2"],
        fontName="Helvetica",
        fontSize=10,
        leading=13,
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True,
    )

    return {
        "title": title_style,
        "h1": h1_style,
        "h2": h2_style,
    }


def _scale_drawing(drawing, max_width=523.0, max_height=320.0):
    """
    Scale a drawing proportionally to fit within a maximum width and height.

    Returns the drawing unchanged if it is None or has a non-positive size. Otherwise applies
    the smaller of the width and height ratios, which can also enlarge the drawing.
    """
    if drawing is None or drawing.width <= 0 or drawing.height <= 0:
        return drawing
    scale = min(max_width / drawing.width, max_height / drawing.height)
    drawing.width *= scale
    drawing.height *= scale
    drawing.scale(scale, scale)
    return drawing


def _build_title(story, styles):
    """
    Append the report title to the story.

    Adds a "Results" paragraph in the title style followed by a 10 pt spacer.
    """
    story.append(Paragraph("Results", styles["title"]))
    story.append(Spacer(1, 10))


def _build_metrics(ctx, story, styles):
    """
    Append the numbered metric sections and their SVG plots to the story.

    Collects the *.svg files directly in ctx.results_dir and assigns them to the sections of
    _METRIC_ORDER by filename prefix. Each non-empty section gets a header, its plots, and a
    page break. Unmatched plots go to a final "Other Metrics" section.
    """
    root_svgs = {p.name: p for p in sorted(ctx.results_dir.glob("*.svg"))}
    handled = set()

    for idx, (section_name, prefixes) in enumerate(_METRIC_ORDER, start=1):
        matching_files = []
        for prefix in prefixes:
            for name, path in sorted(root_svgs.items()):
                if name.startswith(prefix) and name not in handled:
                    matching_files.append(path)
                    handled.add(name)

        if not matching_files:
            continue

        story.append(Paragraph(f"{idx}. {section_name}", styles["h1"]))
        story.append(Spacer(1, 6))

        for svg_path in matching_files:
            _append_plot(story, styles, svg_path)

        story.append(PageBreak())

    remaining = [
        path for name, path in sorted(root_svgs.items()) if name not in handled
    ]
    if remaining:
        story.append(
            Paragraph(f"{len(_METRIC_ORDER) + 1}. Other Metrics", styles["h1"])
        )
        story.append(Spacer(1, 6))
        for svg_path in remaining:
            _append_plot(story, styles, svg_path)
        story.append(PageBreak())


def _append_plot(story, styles, svg_path):
    """
    Append an SVG plot with its title to the story.

    Builds the title from the file stem, converts the SVG with svg2rlg, and scales it. Adds the
    title, the drawing, and spacers as one KeepTogether block, skipping files svg2rlg cannot read.
    """
    label = svg_path.stem.replace("_", " ").title()
    drawing = svg2rlg(str(svg_path))
    if drawing is not None:
        scaled = _scale_drawing(drawing)
        story.append(
            KeepTogether(
                [
                    Paragraph(label, styles["h2"]),
                    Spacer(1, 2),
                    scaled,
                    Spacer(1, 8),
                ]
            )
        )
