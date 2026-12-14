"""Build PDFs for any brief markdown: illustrated (weasyprint) and light text-only (fpdf core fonts).
  python build_docs.py WRITEUP_DAY3.md [--preview]   ->  WRITEUP_DAY3.pdf, WRITEUP_DAY3_light.pdf
Image paths in the markdown are relative to the markdown file's folder."""
import pathlib, re, sys, markdown, weasyprint
from fpdf import FPDF

src = pathlib.Path(sys.argv[1]).resolve()
md = src.read_text()
if "--preview" in sys.argv:
    md = re.sub(r"\{\{[A-Z_]+\}\}", "", md)
elif "{{" in md:
    sys.exit(f"unfilled placeholder in {src.name}")
def fix_lists(t):
    """python-markdown needs a blank line before a list, 4-space nesting and 4-space continuation lines."""
    out, prev = [], ""
    item = re.compile(r"^\s*([-*] |\d+\. )")
    for line in t.split("\n"):
        line = re.sub(r"^ {2,3}(?=\S)", "    ", line)          # nested items and continuation paragraphs
        is_item, prev_item = bool(item.match(line)), bool(item.match(prev))
        top_item = is_item and not line.startswith(" ")
        if is_item and prev.strip() and not prev_item and not prev.startswith("|") and not prev.startswith("    "):
            out.append("")
        elif top_item and prev.startswith("    "):              # back to top level after a nested block
            out.append("")
        out.append(line); prev = line
    return "\n".join(out)


md = fix_lists(md)
CSS = open(pathlib.Path(__file__).parent / "build_pdf.py").read().split('CSS = """')[1].split('"""')[0]
html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{markdown.markdown(md, extensions=['tables', 'sane_lists'])}</body></html>"
out = src.with_suffix(".pdf")
weasyprint.HTML(string=html, base_url=str(src.parent)).write_pdf(out)
print(out, out.stat().st_size)

# light version
m = re.sub(r"!\[[^\]]*\]\([^)]+\)\n\*[^\n]*\*\n?", "", md)
m = re.sub(r"!\[[^\]]*\]\([^)]+\)\n?", "", m)
m += "\n\n*Light text-only version. The illustrated version is " + out.name + ".*\n"
SUB = {"–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "ρ": "rho", "≈": "~", "→": "->", "…": "...",
       "×": "x", "≥": ">=", "≤": "<=", "−": "-", "•": "-", "µ": "u"}
for a, b in SUB.items():
    m = m.replace(a, b)
m = m.encode("latin-1", "replace").decode("latin-1")
h = markdown.markdown(m, extensions=["tables", "sane_lists"]).replace("<hr />", "")
h = re.sub(r"</?t(head|body)>", "", h)
h = re.sub(r"<(td|th)(\s[^>]*)?>(.*?)</\1>", lambda x: f"<{x.group(1)}{x.group(2) or ''}>" + re.sub(r"<[^>]+>", "", x.group(3)) + f"</{x.group(1)}>", h, flags=re.S)
h = re.sub(r"<table>.*?</table>", lambda x: re.sub(r">\s+<", "><", x.group(0)), h, flags=re.S)
h = re.sub(r"<blockquote>\s*<p>(.*?)</p>\s*</blockquote>", r"<p><i>\1</i></p>", h, flags=re.S)
for t in ("h1", "h2", "h3"):
    h = re.sub(f"<{t}>", f'<{t}><font color="#1a3a5c">', h).replace(f"</{t}>", f"</font></{t}>")
pdf = FPDF(format="A4"); pdf.set_margins(18, 16, 18); pdf.set_auto_page_break(True, 16); pdf.add_page()
pdf.set_font("Helvetica", size=10)
pdf.write_html(h, li_prefix_color=(26, 58, 92), table_line_separators=True)
lo = src.with_name(src.stem + "_light.pdf"); pdf.output(str(lo)); print(lo, lo.stat().st_size)
