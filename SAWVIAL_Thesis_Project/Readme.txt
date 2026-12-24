SAWVIAL M.Tech Thesis Project
============================

Main LaTeX source: MTech_thesis.tex
University class: ugthesis.cls (preserved from the supplied template)
Bibliography: thesis_refer.bib
Chapter sources: chapters\
Figures and editable architecture sources: figures\

BUILDING THE THESIS
-------------------
Compile from this directory using the following sequence:

  pdflatex -interaction=nonstopmode MTech_thesis.tex
  bibtex MTech_thesis
  pdflatex -interaction=nonstopmode MTech_thesis.tex
  pdflatex -interaction=nonstopmode MTech_thesis.tex

The final PDF is MTech_thesis.pdf. A TeX installation with the packages used
by the source (including acronym, algorithm, algorithmic, appendices, booktabs,
tabularx, xurl, and hyperref) is required. The supplied university class and
its bibliography style should remain unchanged.

BEFORE UNIVERSITY SUBMISSION
----------------------------
Replace the bracketed registration number, supervisor name and designation,
and Head of Department name in MTech_thesis.tex with the officially confirmed
details. The certificate page is generated from these values. Confirm the
department wording and submission date with the programme office as well.

The figures in figures\ include the architecture and results graphics copied
from the SAWVIAL repository. system-architecture.svg and
system-architecture.mmd are included as editable diagram sources. The other
files in the project root are original template assets; they are retained for
completeness, whether or not each is used by the revised thesis.

EVIDENCE AND INTERPRETATION
--------------------------
The Results chapter reports the current repository snapshot only. Evaluation
labels are automatic and have not been independently reviewed by agronomists.
The answerability classification scores do not measure agronomic correctness.
The current corpus has no records marked human-verified, and the project has
no expert/farmer study, field trial, translation-quality evaluation, or
controlled load benchmark. These distinctions are stated in the thesis and
should be retained in any later revision.

The original input archive was not modified. This folder contains a separate
working copy of the M.Tech project and the compiled thesis PDF once generated.
