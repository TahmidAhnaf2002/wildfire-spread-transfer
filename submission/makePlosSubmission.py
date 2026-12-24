"""Builds the upload folder for PLOS ONE in submission/plos/.

PLOS ONE wants, for a LaTeX manuscript:
  - the manuscript as a PDF with no figures in it,
  - each figure as its own TIFF file, named Fig1.tif, Fig2.tif, ...,
  - supporting information as its own file, named for its label (S1_File),
  - a cover letter of at most one page, with no mention of publication fees.
Funding, competing interests, data availability and author contributions are typed into the
submission form, not written in the manuscript, so they are not files here.

Run from the repository root, after compiling paper-plos/main.tex and paper-plos/supplement.tex with tectonic and running
paper-plos/makePlosFigures.ps1 and paper-plos/makePlosCharts.py:  python submission/makePlosSubmission.py
"""
import shutil
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

root = Path(__file__).resolve().parent.parent
paper = root / "paper-plos"
out = root / "submission" / "plos"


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


if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)

# 1. the manuscript, without figures in it
shutil.copy(paper / "main.pdf", out / "manuscript.pdf")

# 2. the figures, as PLOS names them
figures = sorted((paper / "figures").glob("Fig*.tif"))
if len(figures) != 5:
    raise SystemExit(f"expected 5 figures, found {len(figures)}; run makePlosFigures.ps1 and makePlosCharts.py first")
for figure in figures:
    shutil.copy(figure, out / figure.name)

# 3. supporting information: the supplement, under its S1 File label
shutil.copy(paper / "supplement.pdf", out / "S1_File.pdf")

# 4. the cover letter: one page, and no mention of fees, which PLOS forbids here
writeDocx(out / "cover-letter.docx", [
    ("Ahnaf Tahmid Tausif", True),
    ("Department of Computer Science and Engineering, BRAC University", False),
    ("Dhaka 1212, Bangladesh", False),
    ("ahnaftahmidtausif@gmail.com", False),
    ("", False),
    ("To the Editors of PLOS ONE", True),
    ("", False),
    ("We submit our Research Article, \u201cEvaluating and improving the transferability of deep "
     "neural networks for next-day wildfire spread prediction\u201d, for consideration by PLOS ONE.", False),
    ("", False),
    ("Models that predict where a wildfire will burn the next day are almost always trained and "
     "tested on a single dataset. We asked what happens when such a model is used on another "
     "satellite sensor, another year or another landscape, and we provide a correction for the "
     "problem we found. Trained on Next Day Wildfire Spread (MODIS fire maps) and tested on "
     "WildfireSpreadTS (VIIRS fire maps), four established segmentation networks, two pixel "
     "models and our own compact network all ranked pixels better than persistence but drew "
     "worse fire maps; our network overstated the burnt area by 96 square kilometres per tile on "
     "2021 fires. "
     "We trace this mainly to a change in recorded fire behaviour between the datasets, and present "
     "check-then-re-tune, which estimates that behaviour from past fire maps of the new data, "
     "uses no label of the day to be predicted, and corrects the model only when the behaviour "
     "differs clearly from training. It raises F1 from 0.48-0.53 to 0.61-0.67, level with "
     "persistence but not above it, and costs models that need no correction at most 0.007 F1.", False),
    ("", False),
    ("Earlier work introduced these datasets and compared architectures within one of them. To "
     "our knowledge this is the first study to measure transfer between them in both directions, "
     "to relate the loss to recorded fire behaviour, and to give a correction with a safeguard for "
     "models that do not need it. All data come from the United States, which we state as a limit.", False),
    ("", False),
    ("All code is public under the MIT licence at "
     "https://github.com/TahmidAhnaf2002/wildfire-spread-transfer, with the version used here "
     "archived at https://doi.org/10.5281/zenodo.25610658. A preprint is posted at "
     "https://doi.org/10.5281/zenodo.25343591. The manuscript is not under consideration "
     "elsewhere, and we have had no previous interactions with PLOS about this work.", False),
    ("", False),
    ("We have no preferred Academic Editor and oppose no reviewers. An editor working on remote "
     "sensing of wildfire, or on machine learning for Earth observation, would suit the paper.", False),
    ("", False),
    ("Thank you for considering our work.", False),
    ("", False),
    ("Ahnaf Tahmid Tausif, on behalf of both authors", False),
])

# 5. the LaTeX source, which PLOS asks for only after acceptance; kept here so it is ready
with zipfile.ZipFile(out / "latex-source.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for name in ("main.tex", "refs.bib", "plos2025.bst"):
        z.write(paper / name, name)
    for figure in figures:
        z.write(figure, f"figures/{figure.name}")

# 6. text to paste into the submission form (PLOS keeps these out of the manuscript)
shutil.copy(root / "submission" / "plos-form-text.md", out / "form-text.md")

for path in sorted(out.rglob("*")):
    print(f"{path.relative_to(out)}  {path.stat().st_size / 1024:.0f} KB")
