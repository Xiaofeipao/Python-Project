# Single-Column Project Report

The English manuscript documents the final two-task package assembled on 2026-11-30. It uses an A4 single-column research-paper layout, rather than a journal-branded template.

- `../../report.pdf`: canonical compiled report (9 pages).
- `../../report_latex/report.tex`: editable manuscript and inline workflow figure.
- `../../report_latex`: run `pdflatex` twice to rebuild the PDF.

The report covers scope, single-agent architecture, feedback-guided planning, general tabular/text/image methods, reliability, final-only test access, resource/accounting policy, the two 24-trial experiments, reproducibility, eligibility and limitations. Results are populated from the packaged final models and predictions:

- Coupon: validation 0.758785, test 0.791486 (2008/2537), 24/24 trials.
- Headlines: validation 0.750709, test 0.752785 (2433/3232), 24/24 trials.

The report discloses that released tests were reused during development and that the runtime's development-stage flags still require manual submission review. It does not claim untouched unseen-task performance or formal eligibility.

References identify model/algorithm papers, official pretrained model cards and software sources; course handouts and this project repository are not bibliography entries. Paragraphs after headings are flush left, while subsequent normal paragraphs use a 1.5 em first-line indent and no added paragraph gap.
