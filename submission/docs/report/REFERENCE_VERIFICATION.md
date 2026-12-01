# Reference Verification

The bibliography distinguishes original method papers, exact pretrained model cards,
and implementation documentation. No course rubric or project-repository entry is
used as a method citation. Original model/tool sources were checked during report
preparation; newly added method sources were checked on 1 December 2026.

- Wolpert (1992), Stacked generalization: Elsevier original article, DOI 10.1016/S0893-6080(05)80023-1; publisher search record confirms title, author, year and pages 241-259. Direct DOI retrieval was access-restricted.
- Cover and Hart (1967), Nearest neighbor pattern classification: IEEE original record, DOI 10.1109/TIT.1967.1053964, 13(1), 21-27.
- Cortes and Vapnik (1995), Support-vector networks: Springer original record, DOI 10.1007/BF00994018, 20, 273-297.
- MiniLM: arXiv:2002.10957, Wang et al., 2020.
- MPNet: arXiv:2004.09297, Song et al., 2020.
- ModernBERT: arXiv:2412.13663, Warner et al., 2024.
- Histogram boosting and StratifiedGroupKFold: scikit-learn official documentation, cited as documentation rather than separate papers.

The custom clipped-and-normalized ridge OOF weighting rule is explicitly described
as a project heuristic, not an exact reproduction of Wolpert or an exact constrained
least-squares solution. Exact encoder checkpoints retain their official model-card
citations alongside architectural-paper references. Existing citations identify
CatBoost, LightGBM, XGBoost, random forests, Extra Trees, fastText, TextCNN, GRU,
ResNet, PyTorch, Transformers and scikit-learn through original sources.
