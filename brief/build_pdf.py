"""Render BOARD_BRIEF.md to a clean PDF (brief/BOARD_BRIEF.pdf) with weasyprint."""
import pathlib, markdown, weasyprint

ROOT = pathlib.Path(__file__).resolve().parent.parent
import sys
md = (ROOT / "BOARD_BRIEF.md").read_text()
if "--preview" in sys.argv:
    md = md.replace("{{OVERNIGHT}}", "").replace("{{COST}}", "")
elif "{{" in md:
    sys.exit("unfilled placeholder in BOARD_BRIEF.md")
EMAIL = "--email" in sys.argv
if EMAIL:  # tiny images so the PDF fits inline as a base64 email attachment
    import io, base64, re
    from PIL import Image
    def small(m):
        im = Image.open(ROOT / m.group(2)).convert("RGB")
        im.thumbnail((620, 620))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=45, optimize=True)
        return f"![{m.group(1)}](data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()})"
    md = re.sub(r"!\[([^\]]*)\]\(([^)]+\.jpg)\)", small, md)
body = markdown.markdown(md, extensions=["tables", "sane_lists"])

CSS = """
@page { size: A4; margin: 18mm 18mm 20mm 18mm;
  @bottom-center { content: counter(page) " / " counter(pages); font: 8.5pt 'DejaVu Sans', sans-serif; color: #888; } }
body { font-family: 'DejaVu Sans', 'Liberation Sans', sans-serif; font-size: 10pt; line-height: 1.5; color: #222; }
h1 { font-size: 19pt; line-height: 1.25; margin: 0 0 4pt; color: #1a3a5c; }
h1 + p em { color: #666; }
h2 { font-size: 13.5pt; color: #1a3a5c; border-bottom: 1.5pt solid #1a3a5c; padding-bottom: 2pt; margin-top: 18pt; }
h3 { font-size: 11pt; color: #1a3a5c; margin-top: 12pt; margin-bottom: 3pt; }
p { margin: 4pt 0 6pt; }
ul, ol { margin: 3pt 0 6pt; padding-left: 16pt; }
li { margin: 2pt 0; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9.3pt; page-break-inside: avoid; }
th { background: #1a3a5c; color: white; text-align: left; padding: 4pt 6pt; }
td { border-bottom: 0.6pt solid #ccc; padding: 4pt 6pt; vertical-align: top; }
tr:nth-child(even) td { background: #f4f7fa; }
hr { border: none; border-top: 0.6pt solid #ddd; margin: 12pt 0; }
blockquote { margin: 6pt 0; padding: 6pt 10pt; background: #eef4f9; border-left: 3pt solid #1a3a5c; }
blockquote p { margin: 2pt 0; }
strong { color: #111; }
h2, h3 { page-break-after: avoid; }
p:has(img) { page-break-inside: avoid; margin: 8pt 0 12pt; }
img { width: 100%; border: 0.6pt solid #ccc; border-radius: 3pt; display: block; margin-bottom: 3pt; }
p img + em, p em:only-child { font-size: 8.8pt; color: #555; }
"""
html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
out = ROOT / "brief" / ("BOARD_BRIEF_email.pdf" if EMAIL else "BOARD_BRIEF.pdf")
weasyprint.HTML(string=html, base_url=str(ROOT)).write_pdf(out)
print(out, out.stat().st_size)
