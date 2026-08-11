from __future__ import annotations

import argparse
import csv
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


@dataclass(frozen=True)
class ReportLine:
    text: str
    size: float = 8.2
    weight: str = "normal"
    family: str = "DejaVu Sans"
    spacing: float = 1.0


def _clean_inline(text: str) -> str:
    text = re.sub(r"\[([^]]+)]\(([^)]+)\)", r"\1 (\2)", text)
    return text.replace("**", "").replace("`", "").replace("*", "")


def _paragraph_lines(text: str, prefix: str = "") -> list[ReportLine]:
    cleaned = _clean_inline(text.strip())
    wrapped = textwrap.wrap(
        cleaned,
        width=103,
        initial_indent=prefix,
        subsequent_indent=" " * len(prefix),
        break_long_words=False,
        break_on_hyphens=False,
    )
    return [ReportLine(line) for line in wrapped] or [ReportLine("")]


def _heading_lines(text: str, level: int) -> list[ReportLine]:
    sizes = {1: 15.0, 2: 12.5, 3: 10.5}
    widths = {1: 65, 2: 78, 3: 90}
    spacing = {1: 1.8, 2: 1.55, 3: 1.35}
    return [
        ReportLine(line, sizes[level], "bold", spacing=spacing[level])
        for line in textwrap.wrap(
            _clean_inline(text),
            width=widths[level],
            break_long_words=False,
            break_on_hyphens=False,
        )
    ]


def parse_markdown(markdown: str) -> list[ReportLine]:
    output: list[ReportLine] = []
    paragraph: list[str] = []
    in_code = False
    skipped_document_title = False

    def flush() -> None:
        if paragraph:
            output.extend(_paragraph_lines(" ".join(paragraph)))
            output.append(ReportLine("", spacing=0.45))
            paragraph.clear()

    for raw in markdown.splitlines():
        line = raw.rstrip()
        if line.startswith("```"):
            flush()
            in_code = not in_code
            output.append(ReportLine("", spacing=0.35))
            continue
        if in_code:
            output.append(ReportLine(line, size=7.2, family="DejaVu Sans Mono"))
            continue
        if not line.strip():
            flush()
            continue
        if line.startswith("### "):
            flush()
            output.extend(_heading_lines(line[4:], 3))
            continue
        if line.startswith("## "):
            flush()
            output.extend(_heading_lines(line[3:], 2))
            continue
        if line.startswith("# "):
            flush()
            if not skipped_document_title:
                skipped_document_title = True
                continue
            output.extend(_heading_lines(line[2:], 1))
            continue
        if line.startswith("> "):
            flush()
            output.extend(
                ReportLine(item.text, 8.4, "bold", spacing=1.05)
                for item in _paragraph_lines(line[2:], prefix="   ")
            )
            continue
        if re.match(r"^[-*] ", line):
            flush()
            output.extend(_paragraph_lines(line[2:], prefix="• "))
            continue
        if re.match(r"^\d+\. ", line):
            flush()
            marker, value = line.split(" ", 1)
            output.extend(_paragraph_lines(value, prefix=f"{marker} "))
            continue
        if line.startswith("|"):
            flush()
            if not re.match(r"^\|[\s:|\-]+\|$", line):
                output.append(
                    ReportLine(_clean_inline(line), size=6.5, family="DejaVu Sans Mono", spacing=0.9)
                )
            continue
        paragraph.append(line)
    flush()
    return output


def _new_page(
    pdf: PdfPages,
    page_number: int,
    page_header: str = "Descoberta não supervisionada de atividades com Wi-Fi CSI",
) -> tuple[plt.Figure, float]:
    figure = plt.figure(figsize=(8.27, 11.69))
    figure.text(
        0.055,
        0.975,
        page_header,
        fontsize=7.5,
        color="0.35",
    )
    figure.text(0.945, 0.027, str(page_number), ha="right", fontsize=7.5, color="0.35")
    figure.add_artist(
        plt.Line2D([0.055, 0.945], [0.962, 0.962], transform=figure.transFigure, color="0.82")
    )
    return figure, 0.94


def _add_confidence_page(
    pdf: PdfPages,
    csv_path: Path,
    page_number: int,
    page_header: str = "Descoberta não supervisionada de atividades com Wi-Fi CSI",
) -> None:
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["confidence_metric"] == "combined_confidence"
        ]
    rows.sort(key=lambda row: float(row["coverage"]))
    coverage = [100 * float(row["coverage"]) for row in rows]
    recovery = [100 * float(row["accuracy"]) for row in rows]
    lower = [100 * float(row["bootstrap_ci_low"]) for row in rows]
    upper = [100 * float(row["bootstrap_ci_high"]) for row in rows]

    figure, _ = _new_page(pdf, page_number, page_header)
    figure.text(
        0.08,
        0.90,
        "O ganho prático: saber quando não confiar",
        fontsize=18,
        weight="bold",
    )
    figure.text(
        0.08,
        0.855,
        "A confiança é calculada sem rótulos e permite que a pipeline se abstenha nos casos incertos.",
        fontsize=9.5,
        color="0.25",
    )
    axis = figure.add_axes([0.12, 0.42, 0.78, 0.35])
    axis.plot(coverage, recovery, marker="o", linewidth=2.4, color="#1f5a94")
    axis.fill_between(coverage, lower, upper, color="#1f5a94", alpha=0.14)
    axis.axhline(recovery[-1], color="0.35", linestyle="--", linewidth=1.2)
    for x_value, y_value in zip(coverage, recovery):
        axis.annotate(
            f"{y_value:.1f}%".replace(".", ","),
            (x_value, y_value),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            weight="bold",
        )
    axis.set_xlabel("Cobertura mantida: parcela das gravações em que a pipeline responde")
    axis.set_ylabel("Recuperação posterior da atividade")
    axis.set_xticks([25, 50, 75, 100])
    axis.set_xlim(20, 105)
    axis.set_ylim(44, 77)
    axis.grid(alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    figure.text(
        0.08,
        0.30,
        "Como interpretar",
        fontsize=11,
        weight="bold",
    )
    figure.text(
        0.08,
        0.22,
        "• Em cobertura total, a pipeline tenta interpretar todas as 972 gravações.\n"
        "• Na metade mais confiável, a recuperação sobe para 62,2%.\n"
        "• No quarto mais confiável, a recuperação chega a 69,1%.",
        fontsize=9.5,
        linespacing=1.7,
    )
    figure.text(
        0.08,
        0.095,
        "A curva não substitui o resultado de cobertura total. Ela demonstra que o sistema\n"
        "consegue identificar sozinho quais respostas tendem a ser mais seguras e pode retornar\n"
        "“resultado incerto” em vez de forçar uma interpretação.",
        fontsize=9.5,
        color="0.25",
        linespacing=1.45,
    )
    pdf.savefig(figure)
    plt.close(figure)


def render_report(
    markdown_path: Path,
    output_path: Path,
    plot_path: Path | None,
    confidence_csv_path: Path | None = None,
    cover_title: str = "Descoberta não supervisionada\nde atividades humanas\nusando Wi-Fi CSI",
    cover_subtitle: str = "Relatório técnico dos experimentos confirmatórios com o WiMANS",
    cover_fact: str = "972 gravações  •  54 grupos  •  2, 4 e 5 usuários  •  9 atividades",
    cover_conclusion: str = (
        "Conquista central: sem receber os nomes das atividades, o método encontrou\n"
        "padrões de movimento que voltaram a aparecer em gravações novas."
    ),
    cover_limit: str = (
        "Limite da conclusão: descoberta de atividades compartilhadas;\n"
        "não demonstra separação individual de pessoas em atividades simultâneas diferentes."
    ),
    cover_date: str = "Atualizado em 23 de julho de 2026",
    page_header: str = "Descoberta não supervisionada de atividades com Wi-Fi CSI",
) -> None:
    markdown = markdown_path.read_text(encoding="utf-8")
    lines = parse_markdown(markdown)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(
        output_path,
        metadata={
            "Title": cover_title.replace("\n", " "),
            "Author": "Projeto WiMANS",
            "Subject": "Relatório técnico em português",
            "CreationDate": None,
            "ModDate": None,
        },
    ) as pdf:
        cover = plt.figure(figsize=(8.27, 11.69))
        cover.text(
            0.08,
            0.91,
            cover_title,
            fontsize=25,
            weight="bold",
            va="top",
            linespacing=1.15,
        )
        cover.text(
            0.08,
            0.74,
            "\n".join(textwrap.wrap(cover_subtitle, width=88)),
            fontsize=12,
            color="0.25",
        )
        cover.text(
            0.08,
            0.68,
            cover_fact,
            fontsize=10.5,
            weight="bold",
            color="#1f5a94",
        )
        cover.text(
            0.08,
            0.635,
            "\n".join(textwrap.wrap(cover_conclusion, width=88)),
            fontsize=10.2,
            color="#217346",
            linespacing=1.35,
        )
        if plot_path is not None and plot_path.exists():
            image = mpimg.imread(plot_path)
            axis = cover.add_axes([0.075, 0.30, 0.85, 0.27])
            axis.imshow(image)
            axis.axis("off")
        cover.text(
            0.08,
            0.11,
            "\n".join(textwrap.wrap(cover_limit, width=88)),
            fontsize=10,
            color="0.22",
            linespacing=1.4,
        )
        cover.text(0.08, 0.055, cover_date, fontsize=9, color="0.4")
        pdf.savefig(cover)
        plt.close(cover)

        page_number = 2
        if confidence_csv_path is not None and confidence_csv_path.exists():
            _add_confidence_page(
                pdf, confidence_csv_path, page_number, page_header
            )
            page_number += 1
        figure, y = _new_page(pdf, page_number, page_header)
        for item in lines:
            step = 0.0172 * item.spacing * max(item.size / 8.2, 0.85)
            if y - step < 0.055:
                pdf.savefig(figure)
                plt.close(figure)
                page_number += 1
                figure, y = _new_page(pdf, page_number, page_header)
            figure.text(
                0.065,
                y,
                item.text,
                fontsize=item.size,
                weight=item.weight,
                family=item.family,
                va="top",
            )
            y -= step
        pdf.savefig(figure)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Renderiza o relatório técnico em português.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--confidence-csv", type=Path)
    parser.add_argument("--cover-title")
    parser.add_argument("--cover-subtitle")
    parser.add_argument("--cover-fact")
    parser.add_argument("--cover-conclusion")
    parser.add_argument("--cover-limit")
    parser.add_argument("--cover-date")
    parser.add_argument("--page-header")
    args = parser.parse_args()
    defaults = {
        "cover_title": (
            "Descoberta não supervisionada\nde atividades humanas\nusando Wi-Fi CSI"
        ),
        "cover_subtitle": (
            "Relatório técnico dos experimentos confirmatórios com o WiMANS"
        ),
        "cover_fact": (
            "972 gravações  •  54 grupos  •  2, 4 e 5 usuários  •  9 atividades"
        ),
        "cover_conclusion": (
            "Conquista central: sem receber os nomes das atividades, o método encontrou\n"
            "padrões de movimento que voltaram a aparecer em gravações novas."
        ),
        "cover_limit": (
            "Limite da conclusão: descoberta de atividades compartilhadas;\n"
            "não demonstra separação individual de pessoas em atividades simultâneas diferentes."
        ),
        "cover_date": "Atualizado em 23 de julho de 2026",
        "page_header": "Descoberta não supervisionada de atividades com Wi-Fi CSI",
    }
    render_report(
        args.input,
        args.output,
        args.plot,
        args.confidence_csv,
        **{
            key: getattr(args, key) or value
            for key, value in defaults.items()
        },
    )


if __name__ == "__main__":
    main()
