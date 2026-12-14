"""Compact text-only PDF of BOARD_BRIEF.md (brief/BOARD_BRIEF_light.pdf) using
non-embedded core fonts, small enough to attach to an email as inline base64.
The illustrated version is brief/build_pdf.py."""
import pathlib, re, sys, markdown
from fpdf import FPDF

ROOT = pathlib.Path(__file__).resolve().parent.parent
md = (ROOT / "BOARD_BRIEF.md").read_text()
if "--preview" in sys.argv:
    md = md.replace("{{OVERNIGHT}}", "").replace("{{COST}}", "")
elif "{{" in md:
    sys.exit("unfilled placeholder in BOARD_BRIEF.md")
md = re.sub(r"!\[[^\]]*\]\([^)]+\)\n\*[^\n]*\*\n?", "", md)   # screenshots + captions
md = re.sub(r"!\[[^\]]*\]\([^)]+\)\n?", "", md)
md += ("\n\n*This is the light, text-only version so it fits in an email. "
       "The illustrated version with screenshots is BOARD_BRIEF.pdf.*\n")

SUB = {"–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "ρ": "rho", "≈": "~",
       "→": "->", "…": "...", "×": "x", "≥": ">=", "≤": "<=", "−": "-", "•": "-"}
for a, b in SUB.items():
    md = md.replace(a, b)
md = md.encode("latin-1", "replace").decode("latin-1")

html = markdown.markdown(md, extensions=["tables", "sane_lists"])
html = html.replace("<hr />", "")
html = re.sub(r"</?t(head|body)>", "", html)
html = re.sub(r"<(td|th)(\s[^>]*)?>(.*?)</\1>", lambda m: f"<{m.group(1)}{m.group(2) or ''}>" + re.sub(r"<[^>]+>", "", m.group(3)) + f"</{m.group(1)}>", html, flags=re.S)
html = re.sub(r"</?t(head|body)>", "", html)
html = re.sub(r"<table>.*?</table>", lambda m: re.sub(r">\s+<", "><", m.group(0)), html, flags=re.S)
html = re.sub(r"<h1>", '<h1><font color="#1a3a5c">', html).replace("</h1>", "</font></h1>")
html = re.sub(r"<h2>", '<h2><font color="#1a3a5c">', html).replace("</h2>", "</font></h2>")

pdf = FPDF(format="A4")
pdf.set_margins(18, 16, 18)
pdf.set_auto_page_break(True, 16)
pdf.add_page()
pdf.set_font("Helvetica", size=10)
pdf.write_html(html, li_prefix_color=(26, 58, 92), table_line_separators=True)
out = ROOT / "brief" / "BOARD_BRIEF_light.pdf"
pdf.output(str(out))
print(out, out.stat().st_size)
