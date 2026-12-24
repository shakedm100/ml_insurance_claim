"""Builds report.docx (an editable Word copy of report.pdf) from the same text and numbers.

It runs the content section of tools/build_report.py with Word versions of the helpers
(P, H1, H2, B, fig, table), so the two files cannot drift apart.

Run after the notebook:  .venv/Scripts/python tools/build_report_docx.py
"""
import pathlib
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = (ROOT / "tools" / "build_report.py").read_text(encoding="utf8")
FIG = ROOT / "reports" / "figures"

INK2, ACCENT = RGBColor(0x55, 0x55, 0x55), RGBColor(0x1B, 0x64, 0xBE)
BODY_PT, TEXT_WIDTH_CM = 10, 21.0 - 2 * 1.6

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.6)
sec.top_margin, sec.bottom_margin = Cm(1.4), Cm(1.5)

normal = doc.styles["Normal"]
normal.font.name, normal.font.size = "Arial", Pt(BODY_PT)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
normal.paragraph_format.space_after = Pt(4)
normal.paragraph_format.line_spacing = 1.1
for name, size, color, before in [("Title", 18, None, 0), ("Heading 1", 13, ACCENT, 10), ("Heading 2", 10.5, None, 6)]:
    st = doc.styles[name]
    st.font.name, st.font.size, st.font.bold = "Arial", Pt(size), True
    st.font.color.rgb = color or RGBColor(0x19, 0x19, 0x19)
    rfonts = st.element.rPr.find(qn("w:rFonts"))
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts is not None and rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(3)
    st.paragraph_format.keep_with_next = True

# Footer: title left, page number right.
fp = sec.footer.paragraphs[0]
fp.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM), alignment=2)  # right tab
r = fp.add_run("Claim-cost prediction · ML final project\t")
r.font.size, r.font.color.rgb = Pt(7.5), INK2
r = fp.add_run()
for kind, text in [("begin", None), (None, "PAGE"), ("end", None)]:
    if kind:
        el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
    else:
        el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text
    r._r.append(el)
r.font.size, r.font.color.rgb = Pt(7.5), INK2

TOKEN = re.compile(r"\*\*(.+?)\*\*|(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])|`(.+?)`")


def add_runs(par, text, size=None, color=None):
    """Same tiny markdown as build_report.fmt: **bold**, *italic*, `code`."""
    pos = 0
    for m in TOKEN.finditer(text):
        if m.start() > pos:
            _run(par, text[pos:m.start()], size, color)
        bold, ital, code = m.groups()
        if bold is not None:
            # bold text may itself contain *italic* or `code`
            add_runs_styled(par, bold, size, color, bold=True)
        elif ital is not None:
            _run(par, ital, size, color, italic=True)
        else:
            _run(par, code, size, color, mono=True)
        pos = m.end()
    if pos < len(text):
        _run(par, text[pos:], size, color)


def add_runs_styled(par, text, size, color, bold):
    pos = 0
    for m in TOKEN.finditer(text):
        if m.start() > pos:
            _run(par, text[pos:m.start()], size, color, bold=bold)
        b, i, c = m.groups()
        _run(par, b or i or c, size, color, bold=True, italic=i is not None, mono=c is not None)
        pos = m.end()
    if pos < len(text):
        _run(par, text[pos:], size, color, bold=bold)


def _run(par, text, size, color, bold=False, italic=False, mono=False):
    r = par.add_run(text)
    r.bold, r.italic = bold or None, italic or None
    if mono:
        r.font.name = "Consolas"
        r.font.size = Pt((size or BODY_PT) - 0.8)
    elif size:
        r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color
    return r


# ---- Word versions of the helpers used by build_report.py's content section ----
STYLES = {"body": {}, "small": {"size": 8.5}, "cap": {"size": 8.5, "color": INK2, "center": True},
          "subtitle": {"size": 11, "color": INK2, "center": True}, "title": {"style": "Title", "center": True}}


class _Par:  # what reportlab's Paragraph(text, style) becomes
    def __init__(self, text, style="body"):
        self.text, self.style = text, style


class _Break:
    pass


def emit(item):
    if item is None:
        return
    if isinstance(item, _Break):
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        return
    s = STYLES[item.style]
    if s.get("style"):
        p = doc.add_paragraph(style=s["style"])
        add_runs(p, item.text)
    else:
        p = doc.add_paragraph()
        add_runs(p, item.text, s.get("size"), s.get("color"))
    if s.get("center"):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER


class _Story(list):
    def append(self, item):
        emit(item)

    def __iadd__(self, items):
        for it in items:
            emit(it)
        return self


def P(text, style="body"):
    emit(_Par(text, style))


def H1(text):
    add_runs(doc.add_paragraph(style="Heading 1"), text)


def H2(text):
    add_runs(doc.add_paragraph(style="Heading 2"), text)


def B(*items):
    for t in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        add_runs(p, t)


def fig(name, width_cm, caption):
    doc.add_picture(str(FIG / name), width=Cm(min(width_cm, TEXT_WIDTH_CM)))
    pic = doc.paragraphs[-1]
    pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic.paragraph_format.keep_with_next = True
    P(caption, "cap")


def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(rows, widths, header=True, size=7.8, zebra=True):
    scale = min(1.0, TEXT_WIDTH_CM / sum(widths))
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    fsize = size + 0.8  # Word renders slightly smaller than reportlab at equal pt
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j] * scale)
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            if header and i == 0:
                add_runs_styled(par, str(val), fsize, None, bold=True)
                _shade(cell, "E4ECF7")
            else:
                add_runs(par, str(val), fsize)
                if zebra and i % 2 == 0:
                    _shade(cell, "F1F5FB")
    if header:  # repeat header row on each page
        trPr = t.rows[0]._tr.get_or_add_trPr()
        el = OxmlElement("w:tblHeader"); el.set(qn("w:val"), "true"); trPr.append(el)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ---- run the content section of build_report.py against these helpers ----
start = SRC.index("sh = lambda")
end = SRC.index("\ndef footer(")
ns = {"R": None, "story": _Story(), "P": P, "H1": H1, "H2": H2, "B": B, "fig": fig, "table": table,
      "Paragraph": _Par, "Spacer": lambda *a, **k: None, "PageBreak": _Break, "KeepTogether": lambda xs: xs,
      **{k: k for k in STYLES}}
exec(compile("import json, pathlib\nR = json.loads((pathlib.Path(%r) / 'reports' / 'results.json').read_text(encoding='utf8'))\n"
             % str(ROOT) + SRC[start:end], "build_report.py[content]", "exec"), ns)

doc.core_properties.title = "Predicting Annual Motor-Insurance Claim Cost"
out = ROOT / "report.docx"
doc.save(out)
print(f"wrote {out.name}")
