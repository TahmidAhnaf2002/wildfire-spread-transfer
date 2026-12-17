"""Builds the Environmental Modelling & Software upload folder in submission/ems/.

Run from the repository root after compiling paper-ems/main.tex with tectonic
(keep intermediates so main.bbl exists):  python submission/makeSubmission.py
"""
import re
import shutil
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

root = Path(__file__).resolve().parent.parent
paper = root / "paper-ems"
figs = root / "paper" / "figures"
out = root / "submission" / "ems"


def writeDocx(path, paragraphs):
    """A minimal .docx: each item is (text, bold)."""
    body = []
    for text, bold in paragraphs:
        runProps = "<w:rPr><w:b/></w:rPr>" if bold else ""
        body.append(f'<w:p><w:r>{runProps}<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>')
    document = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                f'<w:body>{"".join(body)}</w:body></w:document>')
    types = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/>'
             '<Override PartName="/word/document.xml" ContentType="application/'
             'vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
            'relationships/officeDocument" Target="word/document.xml"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)


if out.exists():
    shutil.rmtree(out)
(out / "figures").mkdir(parents=True)
main = (paper / "main.tex").read_text(encoding="utf-8")

# 1. Manuscript PDF (with line numbers, as built in paper-ems)
shutil.copy(paper / "main.pdf", out / "manuscript.pdf")

# 2. Figures as separate files, numbered in order of appearance
order = []
for sec in sorted((paper / "sections").glob("*.tex")):
    order += re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", sec.read_text(encoding="utf-8"))
mainCount = sum(1 for sec in sorted((paper / "sections").glob("0*.tex"))
                for _ in re.findall(r"\\includegraphics", sec.read_text(encoding="utf-8")))
appendixLetters = {"fig5-threshold-rules": "B.1", "fig11-heat-maps": "C.1", "fig12-confidence-maps": "D.1"}
for i, name in enumerate(order, start=1):
    src = figs / f"{name}.pdf" if (figs / f"{name}.pdf").exists() else figs / f"{name}.png"
    label = str(i) if i <= mainCount else appendixLetters[name]
    shutil.copy(src, out / "figures" / f"Figure_{label}{src.suffix}")

# 3. Graphical abstract
shutil.copy(figs / "graphical-abstract.pdf", out / "graphical-abstract.pdf")
shutil.copy(figs / "graphical-abstract.png", out / "graphical-abstract.png")

# 4. Highlights (taken from main.tex so they always match)
block = main[main.index(r"\begin{highlights}"):main.index(r"\end{highlights}")]
highlights = [h.strip().replace("--", "\u2013") for h in re.findall(r"\\item (.*)", block)]
for h in highlights:
    assert len(h) <= 85, (len(h), h)
writeDocx(out / "highlights.docx", [("Highlights", True)] + [("\u2022 " + h, False) for h in highlights])

# 5. LaTeX source package (editable source, as the journal requires)
with zipfile.ZipFile(out / "latex-source.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("main.tex", main.replace(r"\graphicspath{{figures/}{../paper/figures/}}", r"\graphicspath{{figures/}}"))
    for name in ["main.bbl", "refs.bib", "elsarticle.cls", "elsarticle-harv.bst"]:
        z.write(paper / name, name)
    for sec in sorted((paper / "sections").glob("*.tex")):
        z.write(sec, f"sections/{sec.name}")
    for name in order:
        src = figs / f"{name}.pdf" if (figs / f"{name}.pdf").exists() else figs / f"{name}.png"
        z.write(src, f"figures/{src.name}")

# 6. Cover letter
title = ("Evaluating and improving the transferability of deep neural networks "
         "for next-day wildfire spread prediction")
letter = [
    ("18 December 2026", False),
    ("", False),
    ("To the Editor-in-Chief,", False),
    ("Environmental Modelling & Software", False),
    ("", False),
    ("Dear Editor,", False),
    ("", False),
    (f"We submit our research article \u201c{title}\u201d for consideration in Environmental Modelling & "
     "Software.", False),
    ("", False),
    ("Deep networks for next-day wildfire spread are usually trained and tested on a single dataset, so it "
     "is unclear whether they can be used where they were not trained. We train established segmentation "
     "networks and a compact model family of our own on the Next Day Wildfire Spread dataset and test them "
     "on WildfireSpreadTS, and we also test the reverse direction, a new year and new elevations. The transferred "
     "models still rank burning pixels well, but their fire maps are worse than simply copying today's fire. "
     "We show that the cause is a change in recorded fire behaviour, partly due to the change of fire "
     "sensor, and we propose a label-free check-then-re-tune procedure that uses only past fire maps of the "
     "new domain. It brings transferred models level with persistence, outperforms four label-free "
     "alternatives, and leaves models that need no correction nearly unchanged.", False),
    ("", False),
    ("We believe the work fits the journal's scope on model evaluation, transferability and AI techniques "
     "for environmental systems. It reports where spread models fail, why, and how to detect and correct "
     "the failure without labels, and all statistics are tested over whole fires with three seeds and a "
     "Holm correction. The code is open source under the MIT licence "
     "(https://github.com/TahmidAhnaf2002/wildfire-spread-transfer; archived version "
     "https://doi.org/10.5281/zenodo.25341198), and both datasets are public.", False),
    ("", False),
    ("We confirm that this manuscript is original, has not been published elsewhere and is not under "
     "consideration by another journal. A preprint is available at "
     "https://doi.org/10.5281/zenodo.25343591. Both authors have approved the submission. The authors "
     "declare no competing interests, and the research received no specific funding. The use of "
     "generative AI tools is declared in the manuscript.", False),
    ("", False),
    ("Thank you for considering our manuscript.", False),
    ("", False),
    ("Sincerely,", False),
    ("", False),
    ("Ahnaf Tahmid Tausif (corresponding author)", False),
    ("Md. Rafi Uddin Auntik", False),
    ("Department of Computer Science and Engineering, BRAC University", False),
    ("Kha 224, Bir Uttam Rafiqul Islam Avenue, Merul Badda, Dhaka 1212, Bangladesh", False),
    ("ahnaftahmidtausif@gmail.com", False),
]
writeDocx(out / "cover-letter.docx", letter)

for p in sorted(out.rglob("*")):
    if p.is_file():
        print(f"{p.relative_to(out)}  {p.stat().st_size // 1024} KB")
