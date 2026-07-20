#!/usr/bin/env python3
"""Render the professor report and decision brief as polished Word documents."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


NAVY = RGBColor(23, 50, 77)
BLUE = RGBColor(46, 116, 181)
MID_BLUE = RGBColor(47, 107, 255)
TEAL = RGBColor(22, 156, 140)
ORANGE = RGBColor(228, 123, 49)
RED = RGBColor(201, 76, 76)
INK = RGBColor(23, 32, 42)
MUTED = RGBColor(102, 112, 133)
PALE = "F2F4F7"
PALE_BLUE = "EAF1F8"
WHITE = RGBColor(255, 255, 255)


def set_run_font(run, *, name="Calibri", size=None, color=None, bold=None, italic=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_margins(cell, *, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths: list[int] | None = None):
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), "9360")
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")
    if widths:
        grid = table._tbl.tblGrid
        for grid_col in list(grid.findall(qn("w:gridCol"))):
            grid.remove(grid_col)
        for width in widths:
            grid_col = OxmlElement("w:gridCol")
            grid_col.set(qn("w:w"), str(width))
            grid.append(grid_col)
        for row in table.rows:
            for index, width in enumerate(widths):
                if index >= len(row.cells):
                    break
                tc_pr = row.cells[index]._tc.get_or_add_tcPr()
                tc_w = tc_pr.find(qn("w:tcW"))
                if tc_w is None:
                    tc_w = OxmlElement("w:tcW")
                    tc_pr.append(tc_w)
                tc_w.set(qn("w:w"), str(width))
                tc_w.set(qn("w:type"), "dxa")


def repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    tr_pr.append(repeat)


def prevent_row_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def add_page_field(paragraph):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, text, end])
    set_run_font(run, size=9, color=MUTED)


def paragraph_bottom_rule(paragraph, color="D7DEE7", size="8"):
    p_pr = paragraph._p.get_or_add_pPr()
    borders = p_pr.find(qn("w:pBdr"))
    if borders is None:
        borders = OxmlElement("w:pBdr")
        p_pr.append(borders)
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)


def configure_document(doc: Document, title: str):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.82)
    section.bottom_margin = Inches(0.78)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.34)
    section.footer_distance = Inches(0.34)
    section.different_first_page_header_footer = False

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for style_name, size, color, before, after in (
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, NAVY, 8, 4),
    ):
        style = doc.styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run("AIBuildAI × DataMaster")
    set_run_font(run, size=9, bold=True, color=NAVY)
    p.add_run("\t")
    run = p.add_run("AUDITABLE RESEARCH PILOT · 13 JULY 2026")
    set_run_font(run, size=8.5, color=MUTED)
    tabs = p.paragraph_format.tab_stops
    tabs.add_tab_stop(Inches(6.5))
    paragraph_bottom_rule(p)

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = fp.add_run("Mohan Ganesh  •  ")
    set_run_font(run, size=9, color=MUTED)
    add_page_field(fp)

    doc.core_properties.title = title
    doc.core_properties.author = "Mohan Ganesh"
    doc.core_properties.subject = "AIBuildAI–DataMaster unified score-lattice research pilot"
    doc.core_properties.keywords = "AIBuildAI, DataMaster, AutoML, data-centric AI, reproducibility"


def add_spacer(doc, points: float):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(points)
    p.paragraph_format.line_spacing = 1
    p.add_run("")


def add_cover(doc: Document):
    add_spacer(doc, 90)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    run = p.add_run("RESEARCH EVIDENCE REPORT")
    set_run_font(run, size=10.5, bold=True, color=ORANGE)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run("Coordinating Model\nand Data Search")
    set_run_font(run, size=30, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(5)
    run = p.add_run("An auditable AIBuildAI–DataMaster score-lattice pilot")
    set_run_font(run, size=15, color=BLUE)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(34)
    run = p.add_run("Implementation · preregistration · falsification · open-task replication")
    set_run_font(run, size=10.5, italic=True, color=MUTED)

    table = doc.add_table(rows=2, cols=3)
    table.style = "Table Grid"
    set_table_geometry(table, [3120, 3120, 3120])
    repeat_table_header(table.rows[0])
    values = [("180 / 180", "REAL OOF CELLS"), ("3", "MEASURED TASKS"), ("₹2.62", "PAID SARVAM COST")]
    for index, (value, label) in enumerate(values):
        cell = table.cell(0, index)
        set_cell_shading(cell, "17324D")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(value)
        set_run_font(run, size=16, bold=True, color=WHITE)
        cell = table.cell(1, index)
        set_cell_shading(cell, "EAF1F8")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(label)
        set_run_font(run, size=8.5, bold=True, color=NAVY)
    add_spacer(doc, 52)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("Mohan Ganesh")
    set_run_font(run, size=12, bold=True, color=NAVY)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run("13 July 2026  ·  CPU-first reproducible pilot")
    set_run_font(run, size=9.5, italic=True, color=MUTED)
    doc.add_page_break()


def add_brief_masthead(doc: Document):
    add_spacer(doc, 18)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("DECISION BRIEF")
    set_run_font(run, size=11, bold=True, color=ORANGE)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("AIBuildAI × DataMaster")
    set_run_font(run, size=24, bold=True, color=NAVY)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(14)
    run = p.add_run("What was built, what the evidence says, and the next research decision")
    set_run_font(run, size=12.5, color=BLUE)
    metadata = doc.add_table(rows=3, cols=2)
    metadata.style = "Table Grid"
    set_table_geometry(metadata, [1800, 7560])
    repeat_table_header(metadata.rows[0])
    for row, values in enumerate(
        [("Prepared by", "Mohan Ganesh"), ("Date", "13 July 2026"), ("Decision", "Approve a multi-task calibrated structural-acquisition extension")]
    ):
        metadata.cell(row, 0).text = values[0]
        metadata.cell(row, 1).text = values[1]
        set_cell_shading(metadata.cell(row, 0), "EAF1F8")
        for col in range(2):
            for run in metadata.cell(row, col).paragraphs[0].runs:
                set_run_font(run, size=9.5, bold=col == 0, color=NAVY if col == 0 else INK)
    add_spacer(doc, 8)


def add_inline(paragraph, text: str):
    pattern = re.compile(r"(\*\*.+?\*\*|`.+?`|\*[^*]+?\*)")
    position = 0
    for match in pattern.finditer(text):
        if match.start() > position:
            run = paragraph.add_run(text[position : match.start()])
            set_run_font(run, size=11, color=INK)
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_run_font(run, size=11, bold=True, color=INK)
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, name="Consolas", size=9.5, color=NAVY)
        else:
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, size=11, italic=True, color=INK)
        position = match.end()
    if position < len(text):
        run = paragraph.add_run(text[position:])
        set_run_font(run, size=11, color=INK)


def add_numbered_block(doc: Document, items: list[str]):
    numbering = doc.part.numbering_part.element
    abstract_ids = [
        int(node.get(qn("w:abstractNumId")))
        for node in numbering.findall(qn("w:abstractNum"))
    ]
    num_ids = [
        int(node.get(qn("w:numId"))) for node in numbering.findall(qn("w:num"))
    ]
    abstract_id = max(abstract_ids, default=0) + 1
    num_id = max(num_ids, default=0) + 1
    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(abstract_id))
    multi = OxmlElement("w:multiLevelType")
    multi.set(qn("w:val"), "singleLevel")
    abstract.append(multi)
    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "0")
    for tag, value in (("start", "1"), ("numFmt", "decimal"), ("lvlText", "%1."), ("lvlJc", "left")):
        node = OxmlElement(f"w:{tag}")
        node.set(qn("w:val"), value)
        level.append(node)
    p_pr = OxmlElement("w:pPr")
    tabs = OxmlElement("w:tabs")
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "num")
    tab.set(qn("w:pos"), "720")
    tabs.append(tab)
    ind = OxmlElement("w:ind")
    ind.set(qn("w:left"), "720")
    ind.set(qn("w:hanging"), "360")
    p_pr.extend([tabs, ind])
    level.append(p_pr)
    abstract.append(level)
    numbering.append(abstract)
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    abstract_ref = OxmlElement("w:abstractNumId")
    abstract_ref.set(qn("w:val"), str(abstract_id))
    num.append(abstract_ref)
    numbering.append(num)
    for item in items:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.line_spacing = 1.167
        p_pr = p._p.get_or_add_pPr()
        num_pr = OxmlElement("w:numPr")
        ilvl = OxmlElement("w:ilvl")
        ilvl.set(qn("w:val"), "0")
        num_id_node = OxmlElement("w:numId")
        num_id_node.set(qn("w:val"), str(num_id))
        num_pr.extend([ilvl, num_id_node])
        p_pr.append(num_pr)
        add_inline(p, item)


def add_table(doc: Document, rows: list[list[str]]):
    if not rows:
        return
    columns = max(len(row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=columns)
    table.style = "Table Grid"
    if columns == 2:
        widths = [3000, 6360]
    elif columns == 3:
        widths = [3000, 3000, 3360]
    elif columns == 4:
        widths = [2400, 2300, 2300, 2360]
    elif columns == 5:
        widths = [2200, 1790, 1790, 1790, 1790]
    else:
        widths = [9360 // columns] * columns
        widths[-1] += 9360 - sum(widths)
    set_table_geometry(table, widths)
    repeat_table_header(table.rows[0])
    for row_index, values in enumerate(rows):
        prevent_row_split(table.rows[row_index])
        for col_index in range(columns):
            cell = table.cell(row_index, col_index)
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if row_index == 0:
                set_cell_shading(cell, PALE)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            value = values[col_index] if col_index < len(values) else ""
            add_inline(p, value)
            numeric = bool(re.match(r"^[+−\-₹0-9.\[\]×]", re.sub(r"\*", "", value)))
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if numeric and col_index > 0 else WD_ALIGN_PARAGRAPH.LEFT
            for run in p.runs:
                run.font.size = Pt(8.4 if columns >= 5 else 9.1)
                if row_index == 0:
                    run.bold = True
                    run.font.color.rgb = NAVY
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)


def add_callout(doc: Document, text: str):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    set_table_geometry(table, [9360])
    repeat_table_header(table.rows[0])
    cell = table.cell(0, 0)
    set_cell_shading(cell, PALE_BLUE)
    set_cell_margins(cell, top=150, bottom=150, start=120, end=120)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    add_inline(p, text)
    for run in p.runs:
        run.font.size = Pt(11.5)
        run.font.italic = True
        run.font.color.rgb = NAVY
    add_spacer(doc, 6)


def add_code(doc: Document, lines: list[str]):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    set_table_geometry(table, [9360])
    repeat_table_header(table.rows[0])
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F7F8FA")
    set_cell_margins(cell, top=100, bottom=100, start=120, end=120)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run("\n".join(lines))
    set_run_font(run, name="Consolas", size=8.2, color=INK)
    add_spacer(doc, 5)


def add_figure(doc: Document, path: Path, caption: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(str(path), width=Inches(6.45))
    doc_pr = run._r.xpath(".//wp:docPr")[0]
    doc_pr.set("descr", caption)
    doc_pr.set("title", path.stem.replace("_", " ").title())
    caption_p = doc.add_paragraph()
    caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_p.paragraph_format.space_before = Pt(0)
    caption_p.paragraph_format.space_after = Pt(6)
    run = caption_p.add_run(caption)
    set_run_font(run, size=8.5, italic=True, color=MUTED)


def parse_markdown(
    doc: Document,
    path: Path,
    root: Path,
    *,
    skip_title=True,
    drop_first_h1=False,
):
    lines = path.read_text(encoding="utf-8").splitlines()
    if skip_title:
        start = next((i for i, line in enumerate(lines) if line.startswith("### Executive finding")), 0)
        lines = ["## Executive summary", *lines[start + 1 :]]
    elif drop_first_h1 and lines and lines[0].startswith("# "):
        lines = lines[1:]
    figures = {
        "Architecture": ("architecture.png", "Figure 1. Enforced model/data edge ownership and the common evidence loop."),
        "R1 — A legal external-data edge improved every held-out domain": ("youtube_external_effect.png", "Figure 2. Prospectively fixed D5 effect by held-out YouTube video; the pooled interval resamples videos and comments."),
        "R2 — U2 found the oracle best, but SEQ was more efficient": ("youtube_systems.png", "Figure 3. Matched system cost and selection regret on the complete hidden-then-revealed YouTube lattice."),
        "R3 — The gain was interaction-specific, not a generic data boost": ("youtube_matrix.png", "Figure 4. Complete 4 × 6 YouTube score lattice after the live policy had stopped."),
        "R4 — Earlier tasks explain why the new test was necessary": ("transfer_reliability.png", "Figure 5. Earlier replication retained additivity but rejected universal anchor transfer."),
        "R5 — The original LLM prior remains a rejected hypothesis": ("policy_cost.png", "Figure 6. Median measured cost to the exact best Spooky cell across 1,000 simulations."),
    }
    page_break_before = {
        "Results",
        "What the project proves—and what it does not",
        "Recommended next study",
        "Reproducibility snapshot",
    }
    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        if not line:
            index += 1
            continue
        if line.startswith("```"):
            index += 1
            code = []
            while index < len(lines) and not lines[index].startswith("```"):
                code.append(lines[index])
                index += 1
            add_code(doc, code)
            index += 1
            continue
        if line.startswith("|") and index + 1 < len(lines) and re.match(r"^\|?\s*:?-+", lines[index + 1]):
            rows = []
            header = [value.strip() for value in line.strip().strip("|").split("|")]
            rows.append(header)
            index += 2
            while index < len(lines) and lines[index].startswith("|"):
                rows.append([value.strip() for value in lines[index].strip().strip("|").split("|")])
                index += 1
            add_table(doc, rows)
            continue
        heading = re.match(r"^(#{1,4})\s+(.+)$", line)
        if heading:
            hashes, title = heading.groups()
            level = {1: 1, 2: 1, 3: 2, 4: 3}[len(hashes)]
            p = doc.add_paragraph(style=f"Heading {level}")
            p.paragraph_format.page_break_before = title in page_break_before
            add_inline(p, title)
            if title in figures:
                filename, caption = figures[title]
                add_figure(doc, root / "reports/figures" / filename, caption)
            index += 1
            continue
        if line.startswith(">"):
            quote = []
            while index < len(lines) and lines[index].startswith(">"):
                quote.append(lines[index][1:].strip())
                index += 1
            add_callout(doc, " ".join(quote))
            continue
        bullet = re.match(r"^-\s+(.+)$", line)
        numbered = re.match(r"^\d+\.\s+(.+)$", line)
        if bullet:
            text = bullet.group(1)
            index += 1
            continuation = []
            while index < len(lines):
                candidate = lines[index].rstrip()
                if not candidate or re.match(r"^(?:-|\d+\.)\s+", candidate) or candidate.startswith(("#", "|", ">", "```")):
                    break
                continuation.append(candidate)
                index += 1
            if continuation:
                text += " " + " ".join(continuation)
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Inches(0.5)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.167
            add_inline(p, text)
            continue
        if numbered:
            items = []
            while index < len(lines):
                current = re.match(r"^\d+\.\s+(.+)$", lines[index].rstrip())
                if not current:
                    break
                text = current.group(1)
                index += 1
                continuation = []
                while index < len(lines):
                    candidate = lines[index].rstrip()
                    if not candidate or re.match(r"^(?:-|\d+\.)\s+", candidate) or candidate.startswith(("#", "|", ">", "```")):
                        break
                    continuation.append(candidate)
                    index += 1
                if continuation:
                    text += " " + " ".join(continuation)
                items.append(text)
                if index < len(lines) and not re.match(r"^\d+\.\s+", lines[index].rstrip()):
                    break
            add_numbered_block(doc, items)
            continue
        paragraph_lines = [line]
        index += 1
        while index < len(lines):
            candidate = lines[index].rstrip()
            if not candidate or candidate.startswith(("#", "|", ">", "```")) or re.match(r"^(?:-|\d+\.)\s+", candidate):
                break
            paragraph_lines.append(candidate)
            index += 1
        p = doc.add_paragraph()
        add_inline(p, " ".join(paragraph_lines))


def build_report(root: Path, output: Path):
    doc = Document()
    configure_document(doc, "Coordinating Model and Data Search")
    add_cover(doc)
    parse_markdown(doc, root / "reports/professor_report.md", root, skip_title=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)


def build_brief(root: Path, output: Path):
    doc = Document()
    configure_document(doc, "AIBuildAI × DataMaster Decision Brief")
    add_brief_masthead(doc)
    parse_markdown(
        doc,
        root / "reports/professor_brief.md",
        root,
        skip_title=False,
        drop_first_h1=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    build_report(root, root / "deliverables/AIBuildAI_DataMaster_Research_Report.docx")
    build_brief(root, root / "deliverables/AIBuildAI_DataMaster_Professor_Brief.docx")
    print(root / "deliverables/AIBuildAI_DataMaster_Research_Report.docx")
    print(root / "deliverables/AIBuildAI_DataMaster_Professor_Brief.docx")


if __name__ == "__main__":
    main()
