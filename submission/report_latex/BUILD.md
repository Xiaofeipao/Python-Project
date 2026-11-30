# Building the Report

Compile `report.tex` twice using pdfLaTeX:

```text
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
```

Copy the resulting PDF to `../report.pdf`. The source uses the standard article
class, A4 paper, 11-point Times-style text, 25 mm margins and one column.
Standard packages include fontenc, mathptmx, amsmath, amssymb, graphicx, booktabs,
array, tabularx, geometry, microtype, fancyhdr, enumitem, titlesec and hyperref.
The diagram and bibliography are embedded; no external figure or BibTeX run is
needed. Accuracy remains blank pending matching final evaluation evidence.
The report describes only the source and setup tools included in this package.
