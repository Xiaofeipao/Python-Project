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
needed. Results come from the packaged Coupon and Headlines 24-trial runs; the
report does not claim formal eligibility or untouched unseen-task performance.

Keep `\date{}` empty and do not add a manuscript-status subtitle below the authors. Body citation numbers link to bibliography entries; bibliography back-reference page numbers link back to the cited pages. Compile three times after changing references or pagination.
