"""Сборка итогового отчёта .docx из markdown-разделов."""
import os
import re
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
import latex2mathml.converter as l2m
from lxml import etree
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(ROOT, "report")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "Отчёт_регрессионный_анализ_CRISP-DM.docx")

FONT = "Times New Roman"

XSL = "C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL"
_TRANSFORM = None


def add_math(par, tex):
    """Вставляет формулу как настоящий объект Word (OMML)."""
    global _TRANSFORM
    if _TRANSFORM is None:
        _TRANSFORM = etree.XSLT(etree.parse(XSL))
    mml = etree.fromstring(l2m.convert(tex).encode("utf-8"))
    par._p.append(parse_xml(etree.tostring(_TRANSFORM(mml), encoding="unicode")))


def math_to_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", s)
    repl = {
        r"\times": "×", r"\cdot": "·", r"\le": "≤", r"\ge": "≥", r"\in": "∈",
        r"\sum": "Σ", r"\ln": "ln", r"\log": "log", r"\beta": "β", r"\alpha": "α",
        r"\varepsilon": "ε", r"\epsilon": "ε", r"\sigma": "σ", r"\hat": "",
        r"\mathbb{1}": "1", r"\qquad": "  ", r"\,": " ", r"\left": "", r"\right": "",
        r"\operatorname{logit}": "logit", r"\;": " ", r"\quad": "  ",
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    s = s.replace("^2", "²").replace("^3", "³")
    s = re.sub(r"_\{([^{}]*)\}", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\\", "")
    return re.sub(r"\s{2,}", " ", s).strip()


TOKEN = re.compile(r"(\*\*.+?\*\*|`.+?`|\$.+?\$|\*[^*]+?\*)")


def add_runs(par, text, size=None, bold=False, italic=False, color=None):
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            add_runs(par, part[2:-2], size=size, bold=True, italic=italic, color=color)
            continue
        if part.startswith("*") and part.endswith("*") and len(part) > 2 and not part.startswith("**"):
            add_runs(par, part[1:-1], size=size, bold=bold, italic=True, color=color)
            continue
        if part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = par.add_run(part[1:-1])
            run.bold = bold
            run.italic = italic
            run.font.name = "Consolas"
            run.font.size = Pt((size or 14) - 2)
            if color:
                run.font.color.rgb = color
            continue
        if part.startswith("$") and part.endswith("$") and len(part) > 2:
            add_math(par, part[1:-1])
            continue
        run = par.add_run(part)
        run.bold = bold
        run.italic = italic
        run.font.name = FONT
        if size:
            run.font.size = Pt(size)
        if color:
            run.font.color.rgb = color


def set_par(par, first_indent=Cm(1.25), spacing=1.5, before=0, after=0,
            align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    pf = par.paragraph_format
    pf.first_line_indent = first_indent
    pf.line_spacing = spacing
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.alignment = align


def add_para(doc, text, **kw):
    p = doc.add_paragraph()
    set_par(p, **kw)
    add_runs(p, text)
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(1.25)
    pf.first_line_indent = Cm(-0.5)
    pf.line_spacing = 1.5
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(p, "– " + text)


def add_numbered(doc, num, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(1.25)
    pf.first_line_indent = Cm(-0.6)
    pf.line_spacing = 1.5
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(p, f"{num}. " + text)


def add_code(doc, lines):
    for ln in lines:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(1.0)
        pf.first_line_indent = Cm(0)
        pf.line_spacing = 1.0
        pf.space_after = Pt(0)
        run = p.add_run(ln if ln else " ")
        run.font.name = "Consolas"
        run.font.size = Pt(8.5)
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    doc.add_paragraph()


def add_image(doc, alt, rel_path):
    path = os.path.join(REP, rel_path)
    if not os.path.exists(path):
        return
    w, h = Image.open(path).size
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    if w / h >= 15.5 / 22.0:
        p.add_run().add_picture(path, width=Cm(15.5))
    else:
        p.add_run().add_picture(path, height=Cm(22.0))

    cap = doc.add_paragraph()
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Cm(0)
    cap.paragraph_format.space_after = Pt(10)
    cap.paragraph_format.line_spacing = 1.0
    add_runs(cap, alt, size=12)


def add_table(doc, rows):
    if len(rows) < 2:
        return
    cells = []
    for r in rows:
        if re.match(r"^\|[\s:|-]+\|$", r):
            continue
        safe = r.replace("\\|", "\u0001")
        parts = [c.strip().replace("\u0001", "|") for c in safe.strip().strip("|").split("|")]
        cells.append(parts)
    ncol = max(len(r) for r in cells)
    table = doc.add_table(rows=len(cells), cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    tblPr = table._tbl.tblPr
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:type"), "pct")
    tblW.set(qn("w:w"), "5000")
    tblPr.append(tblW)

    for i, row in enumerate(cells):
        trPr = table.rows[i]._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        if i == 0:
            hdr = OxmlElement("w:tblHeader")
            hdr.set(qn("w:val"), "true")
            trPr.append(hdr)
        for j in range(ncol):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, row[j] if j < len(row) else "", size=11, bold=(i == 0))
    doc.add_paragraph()


def add_heading(doc, level, text):
    text = re.sub(r"\$(.+?)\$", lambda m: math_to_text(m.group(1)), text)
    text = text.replace("**", "").replace("`", "")
    if level == 1:
        p = doc.add_paragraph()
        p.paragraph_format.page_break_before = True
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(18)
        p.paragraph_format.first_line_indent = Cm(0)
        p.style = doc.styles["Heading 1"]
        run = p.add_run(text)
        run.font.name = FONT
        run.font.size = Pt(16)
        run.bold = True
        run.font.color.rgb = RGBColor(0, 0, 0)
    elif level == 2:
        p = doc.add_paragraph()
        p.style = doc.styles["Heading 2"]
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.first_line_indent = Cm(1.25)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = FONT
        run.font.size = Pt(14)
        run.bold = True
        run.font.color.rgb = RGBColor(0, 0, 0)
    else:
        p = doc.add_paragraph()
        p.style = doc.styles["Heading 3"]
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.first_line_indent = Cm(1.25)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = FONT
        run.font.size = Pt(12.5)
        run.bold = True
        run.italic = True
        run.font.color.rgb = RGBColor(0, 0, 0)


def render_md(doc, text):
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            add_code(doc, buf)
            continue
        if line.strip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            add_table(doc, rows)
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            add_heading(doc, len(m.group(1)), m.group(2))
            i += 1
            continue
        m = re.match(r"^!\[(.*?)\]\((.*?)\)", line)
        if m:
            add_image(doc, m.group(1), m.group(2))
            i += 1
            continue
        if re.match(r"^[-*]\s+", line):
            buf = []
            while i < len(lines) and re.match(r"^[-*]\s+", lines[i]):
                buf.append(re.sub(r"^[-*]\s+", "", lines[i]))
                i += 1
            for k, b in enumerate(buf, 1):
                add_bullet(doc, b)
            continue
        if re.match(r"^\d+\.\s+", line):
            buf = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i]):
                buf.append(re.sub(r"^\d+\.\s+", "", lines[i]))
                i += 1
            for k, b in enumerate(buf, 1):
                add_numbered(doc, k, b)
            continue
        if line.startswith(">"):
            i += 1
            continue
        if line.strip() in ("---", "***"):
            i += 1
            continue
        buf = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
                r"^(#{1,4}\s|\||!\[|```|[-*]\s|\d+\.\s|>)", lines[i]):
            buf.append(lines[i])
            i += 1
        add_para(doc, " ".join(buf))


def read(name):
    with open(os.path.join(REP, name), encoding="utf-8-sig") as f:
        return f.read().replace("\\$", "$")


def setup(doc):
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(14)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.paragraph_format.line_spacing = 1.5

    sec = doc.sections[0]
    sec.left_margin = Cm(3)
    sec.right_margin = Cm(1.5)
    sec.top_margin = Cm(2)
    sec.bottom_margin = Cm(2)

    settings = doc.settings.element
    upd = OxmlElement("w:updateFields")
    upd.set(qn("w:val"), "true")
    settings.append(upd)


def title_page(doc):
    def c(text, size=14, bold=False, before=0, after=0, caps=False):
        p = doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.line_spacing = 1.15
        run = p.add_run(text.upper() if caps else text)
        run.font.name = FONT
        run.font.size = Pt(size)
        run.bold = bold

    c("Министерство науки и высшего образования Российской Федерации", 12)
    c("[Наименование образовательной организации]", 12, after=6)
    c("[Институт / факультет]", 12)
    c("[Кафедра]", 12, after=34)

    c("КУРСОВАЯ РАБОТА", 18, bold=True, after=8)
    c("по дисциплине «[Название дисциплины]»", 14, after=28)
    c("на тему:", 14, after=6)
    c("«Регрессионный анализ факторов трудоустройства граждан, "
      "обратившихся в центры занятости населения РФ»", 15, bold=True, after=36)

    for line in ["Выполнил(а): студент(ка) группы [номер]",
                 "[Фамилия И. О.]",
                 "",
                 "Научный руководитель:",
                 "[учёная степень, звание]",
                 "[Фамилия И. О.]"]:
        p = doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.15
        run = p.add_run(line)
        run.font.name = FONT
        run.font.size = Pt(13)

    for _ in range(1):
        doc.add_paragraph()
    c("[Город] – 2026", 13)


def add_toc(doc):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(12)
    run = p.add_run("СОДЕРЖАНИЕ")
    run.font.name = FONT
    run.font.size = Pt(16)
    run.bold = True

    p = doc.add_paragraph()
    run = p.add_run()
    f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve")
    instr.text = r'TOC \o "1-1" \h \z \u'
    f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "Оглавление обновится при открытии документа в Word"
    f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end")
    run._r.append(f1); run._r.append(instr); run._r.append(f2); run._r.append(t); run._r.append(f3)


def add_page_numbers(doc, section):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.text = "PAGE"
    f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "end")
    run._r.append(f1); run._r.append(instr); run._r.append(f2)
    run.font.name = FONT
    run.font.size = Pt(12)

    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:start"), "1")
    section._sectPr.append(pg)


def build():
    doc = Document()
    setup(doc)

    title_page(doc)

    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    add_page_numbers(doc, sec)
    add_toc(doc)

    files = [
        "00_intro.md",
        "00_theory.md",
        "01_business_understanding.md",
        "02_data_understanding.md",
        "03_data_preparation.md",
        "04_modeling.md",
        "05_evaluation.md",
        "06_deployment.md",
        "07_conclusion.md",
        "08_references.md",
        "09_appendix.md",
    ]
    for name in files:
        render_md(doc, read(name))

    doc.save(OUT)
    print("saved:", OUT)


if __name__ == "__main__":
    build()




