"""Build a WPS-ready DOCX from the checked report Markdown."""

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.shared import RGBColor


ROOT = Path(__file__).parent
SOURCE = ROOT / "028123088_张浩栋_可溯源RAG问答Agent_报告.md"
TARGET = SOURCE.with_suffix(".docx")


def font(run, size=10.5, bold=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")


def add_inline(paragraph, content, size=10.5):
    for part in re.split(r"(\*\*.*?\*\*|`[^`]+`)", content):
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**")
        value = part[2:-2] if bold else part.strip("`") if part.startswith("`") else part
        font(paragraph.add_run(value), size, bold)


def main():
    text = SOURCE.read_text(encoding="utf-8")
    if "待填入" in text:
        raise RuntimeError("Report still contains unverified result placeholder")
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.1)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.2)
    document.styles["Normal"].paragraph_format.line_spacing = 1.35
    document.styles["Normal"].paragraph_format.space_after = Pt(5)
    for style_name, size in (("Title", 18), ("Heading 1", 14)):
        style = document.styles[style_name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    title_style = document.styles["Title"]
    title_style.font.color.rgb = RGBColor(0, 0, 0)
    title_style.paragraph_format.space_after = Pt(14)
    title_ppr = title_style._element.get_or_add_pPr()
    for border in title_ppr.findall(qn("w:pBdr")):
        title_ppr.remove(border)
    lines = text.splitlines()
    on_cover = True
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not line.strip():
            continue
        if line == "<!-- pagebreak -->":
            document.add_page_break()
            on_cover = False
            continue
        picture = re.fullmatch(r"!\[(.+)\]\((.+\.png)\)", line)
        if picture:
            path = ROOT / picture.group(2)
            if not path.is_file():
                raise FileNotFoundError(path)
            para = document.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.keep_with_next = True
            para.add_run().add_picture(str(path), width=Cm(12.5 if path.name == 'final_input.png' else 14.8))
            caption = document.add_paragraph()
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(caption, picture.group(1), 9)
            continue
        if line.startswith("|"):
            rows = [line]
            while index < len(lines) and lines[index].startswith("|"):
                rows.append(lines[index])
                index += 1
            cells = [[value.strip() for value in row.strip("|").split("|")] for row in rows]
            cells = [row for row in cells if not all(re.fullmatch(r":?-{3,}:?", value) for value in row)]
            table = document.add_table(rows=0, cols=len(cells[0]))
            table.style = "Table Grid"
            table.autofit = False
            for row_number, values in enumerate(cells):
                row = table.add_row()
                for column, value in enumerate(values):
                    cell = row.cells[column]
                    cell.width = Cm((4.1, 5.0, 6.4)[column])
                    para = cell.paragraphs[0]
                    para.paragraph_format.space_after = Pt(0)
                    para.paragraph_format.line_spacing = 1.0
                    font(para.add_run(value), 8.5, row_number == 0)
            document.add_paragraph()
            continue
        if line.startswith("# "):
            para = document.add_paragraph(style="Title")
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if on_cover:
                para.paragraph_format.space_before = Pt(80)
            para.paragraph_format.space_after = Pt(14)
            add_inline(para, line[2:], 18)
            for run in para.runs:
                run.bold = True
        elif line.startswith("## "):
            if line.startswith("## 附录 A"):
                document.add_page_break()
            para = document.add_paragraph(style="Heading 1")
            para.paragraph_format.space_before = Pt(11)
            para.paragraph_format.space_after = Pt(7)
            add_inline(para, line[3:], 14)
            for run in para.runs:
                run.bold = True
        else:
            para = document.add_paragraph()
            if on_cover:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                para.paragraph_format.space_after = Pt(17)
            elif not line.startswith("[") and not line.startswith("关键词："):
                para.paragraph_format.first_line_indent = Cm(0.74)
            add_inline(para, line)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    font(footer.add_run("第 "), 9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    font(footer.add_run(" 页"), 9)
    document.save(TARGET)
    print(TARGET)


if __name__ == "__main__":
    main()
