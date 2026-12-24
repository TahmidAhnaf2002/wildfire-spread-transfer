"""Builds the upload folder for Remote Sensing Applications: Society and Environment
in submission/rsase/.

Run from the repository root after compiling main.tex and supplement.tex in paper-rsase with
tectonic (keep intermediates so the .bbl files exist):  python submission/makeRsaseSubmission.py
"""
import re
import shutil
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

root = Path(__file__).resolve().parent.parent
paper = root / "paper-rsase"
figDirs = [paper / "figures", root / "paper" / "figures"]
out = root / "submission" / "rsase"


def writeDocx(path, paragraphs):
    """A minimal .docx: each item is (text, bold)."""
    body = "".join(
        f'<w:p><w:r>{"<w:rPr><w:b/></w:rPr>" if bold else ""}'
        f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>' for text, bold in paragraphs)
    head = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    office = "http://schemas.openxmlformats.org"
    document = (f'{head}<w:document xmlns:w="{office}/wordprocessingml/2006/main">'
                f"<w:body>{body}</w:body></w:document>")
    types = (f'{head}<Types xmlns="{office}/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/>'
             '<Override PartName="/word/document.xml" ContentType="application/'
             'vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
    rels = (f'{head}<Relationships xmlns="{office}/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{office}/officeDocument/2006/relationships/officeDocument" '
            'Target="word/document.xml"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)


def findFigure(name):
    for folder in figDirs:
        for ext in (".pdf", ".png"):
            if (folder / (name + ext)).exists():
                return folder / (name + ext)
    raise FileNotFoundError(name)


def figuresIn(texFiles):
    found = []
    for tex in texFiles:
        found += re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex.read_text(encoding="utf-8"))
    return found


if out.exists():
    shutil.rmtree(out)
(out / "figures").mkdir(parents=True)
main = (paper / "main.tex").read_text(encoding="utf-8")
sections = sorted((paper / "sections").glob("*.tex"))
mainFigures = figuresIn(sections)
allFigures = mainFigures + figuresIn([paper / "supplement.tex"])

# 1. PDFs
shutil.copy(paper / "main.pdf", out / "manuscript.pdf")
shutil.copy(paper / "supplement.pdf", out / "supplementary-material.pdf")

# 2. Figures of the main text as separate files, numbered in order of appearance
for i, name in enumerate(mainFigures, start=1):
    src = findFigure(name)
    shutil.copy(src, out / "figures" / f"Figure_{i}{src.suffix}")

# 3. Graphical abstract
for ext in (".pdf", ".png"):
    shutil.copy(root / "paper" / "figures" / f"graphical-abstract{ext}", out / f"graphical-abstract{ext}")

# 4. Highlights (taken from main.tex so they always match)
block = main[main.index(r"\begin{highlights}"):main.index(r"\end{highlights}")]
highlights = [h.strip().replace("--", "\u2013").replace("$^2$", "\u00b2") for h in re.findall(r"\\item (.*)", block)]
assert 3 <= len(highlights) <= 5
for h in highlights:
    assert len(h) <= 85 and "$" not in h, (len(h), h)
writeDocx(out / "highlights.docx", [("Highlights", True)] + [("\u2022 " + h, False) for h in highlights])

# 5. LaTeX source package
with zipfile.ZipFile(out / "latex-source.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for tex in [paper / "main.tex", paper / "supplement.tex"]:
        z.writestr(tex.name, tex.read_text(encoding="utf-8").replace(
            r"\graphicspath{{figures/}{../paper/figures/}}", r"\graphicspath{{figures/}}"))
    for name in ["main.bbl", "supplement.bbl", "refs.bib", "elsarticle.cls", "elsarticle-harv.bst"]:
        z.write(paper / name, name)
    for sec in sections:
        z.write(sec, f"sections/{sec.name}")
    for name in dict.fromkeys(allFigures):
        src = findFigure(name)
        z.write(src, f"figures/{src.name}")

# 6. Cover letter
title = ("Evaluating and improving the transferability of deep neural networks "
         "for next-day wildfire spread prediction")
journal = "Remote Sensing Applications: Society and Environment"
letter = f"""24 December 2026

To the Editor-in-Chief,
{journal}

Dear Editor,

We submit our research paper \u201c{title}\u201d for consideration in {journal}.

Satellite fire maps are now used to train networks that predict where a wildfire will burn the next day, and your journal has published work on this task. These networks are almost always tested on the dataset they were trained on. We ask what happens when such a model meets another satellite record, another year or another landscape. We move models between two public datasets for the United States, one based on MODIS and one on VIIRS fire maps.

The moved models still rank burning pixels well, but their fire maps are worse than simply copying today's fire. On fires of 2021 the uncorrected map showed on average 96 km\u00b2 too much fire per tile, where 70 km\u00b2 burned. We show that the cause is a change in recorded fire behaviour, partly due to the sensor, and we propose a simple check that uses only past fire maps to find and correct the problem. It brings the moved models level with persistence and leaves models that need no correction nearly unchanged.

We believe the paper fits the journal because it concerns a natural hazard, it matters wherever a fire model built on one satellite record is used with another, and it reports in km\u00b2 where the maps are wrong and what this means for fire managers. The study is limited to the United States, and we say so clearly. The main text is slightly longer than 6000 words with tables and references; the details are in the supplementary material. The code is open source (https://github.com/TahmidAhnaf2002/wildfire-spread-transfer; archived at https://doi.org/10.5281/zenodo.25341198).

The manuscript is original, has not been published elsewhere and is not under consideration by another journal. A preprint of an earlier, longer version is available at https://doi.org/10.5281/zenodo.25343591. Both authors have approved the submission. We declare no competing interests, and the research received no specific funding. The use of generative AI tools is declared in the manuscript.

Thank you for considering our manuscript.

Sincerely,

Ahnaf Tahmid Tausif (corresponding author)
Md. Rafi Uddin Auntik
Department of Computer Science and Engineering, BRAC University
Kha 224, Bir Uttam Rafiqul Islam Avenue, Merul Badda, Dhaka 1212, Bangladesh
ahnaftahmidtausif@gmail.com"""
writeDocx(out / "cover-letter.docx", [(line, False) for line in letter.split("\n")])

# 7. Statement for studies in humans/animals (a required file in the RSASE form)
writeDocx(out / "ethics-statement.docx", [
    ("Statement for studies in humans/animals", True),
    ("Not applicable. This study did not involve human participants or animals. It used only publicly "
     "available satellite, weather, vegetation, terrain and gridded population datasets.", False)])

for p in sorted(out.rglob("*")):
    if p.is_file():
        print(f"{p.relative_to(out)}  {p.stat().st_size // 1024} KB")
