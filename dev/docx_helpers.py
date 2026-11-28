# Small helpers for building the A4 report with python-docx and converting it with Word.
import os, re, subprocess
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

def new_doc():
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2)
    st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(2); st.paragraph_format.line_spacing = 1.0
    for lvl, size in [(1, 12), (2, 10.5)]:
        h = d.styles[f"Heading {lvl}"]; h.font.name = "Calibri"; h.font.size = Pt(size)
        h.font.color.rgb = RGBColor(0x1b, 0x3a, 0x5c); h.font.bold = True
        h.paragraph_format.space_before = Pt(5 if lvl == 1 else 3); h.paragraph_format.space_after = Pt(1)
    return d

def para(d, text, size=None, italic=False, align=None, after=2):
    """Paragraph with **bold** spans."""
    p = d.add_paragraph()
    for part in re.split(r"(\*\*[^*]+\*\*)", text):
        if not part: continue
        r = p.add_run(part.strip("*") if part.startswith("**") else part)
        r.bold = part.startswith("**"); r.italic = italic
        if size: r.font.size = Pt(size)
    if align == "center": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(after)
    return p

def figure(d, path, width_cm, caption=None):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Cm(width_cm)); p.paragraph_format.space_after = Pt(0)
    if caption: para(d, caption, size=8.5, italic=True, align="center", after=3)

def figures_row(d, paths, widths_cm, caption=None):
    t = d.add_table(rows=1, cols=len(paths))
    for c, pth, w in zip(t.rows[0].cells, paths, widths_cm):
        p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(pth, width=Cm(w))
    if caption: para(d, caption, size=8.5, italic=True, align="center", after=3)

def to_pdf(docx_path):
    """Convert with Microsoft Word (COM) and return the PDF path."""
    src = os.path.abspath(docx_path); pdf = src[:-5] + ".pdf"
    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"$doc = $w.Documents.Open('{src}'); $doc.SaveAs([ref]'{pdf}', [ref]17); $doc.Close(); $w.Quit()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    return pdf
