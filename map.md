# Research guide · 研究导航

[English overview](README.md) · [中文首页](README.zh-CN.md) · [PDF](output/pdf/AME-Chen-Yu.pdf) · [中文全文](paper/manuscript_zh.md)

| Paper section | Files |
| --- | --- |
| §3. Theory and numerical mechanisms | [Mathematical experiments](ame/math_experiments.py), [state models](ame/longitudinal_v4_state.py) |
| §4. Windowed statistics and indexed repair | [WindowedAbelianState, IndexedDisambiguator and genesis](ame/longitudinal_v4_unified.py) |
| §5.1. Evidence retrieval | [Closed-loop graphs](ame/longitudinal_v4_closed.py), [retrieval](ame/longitudinal_v4_retrieval.py), [LoCoMo adapter](ame/locomo_plasticity.py) |
| §5.2. State recovery and repair | [Offline reproduction](verify_release.py), [tests](tests/test_longitudinal_v4_unified.py) |
| §5.3. Question answering | [Prompting and scoring](ame/longitudinal_v4_llm.py) |
| Appendix B. Experiment inputs | [Protocol](docs/longitudinal-v4-unified-protocol.md), [locked inputs](docs/longitudinal-v4-unified-lock.json), [metrics](paper/data/paper_metrics.json) |
| Local API and worker | [Service guide](service/README.md), [service code map](service/map.md) |

## Build the paper

Use a TeX distribution with pdfLaTeX, BibTeX, and the packages listed in [main.tex](paper/main.tex). Run in a disposable copy to keep build files separate.

~~~sh
cd paper
pdflatex -no-shell-escape -halt-on-error main.tex
bibtex main
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
~~~

The result is `paper/main.pdf`. The [downloadable PDF](output/pdf/AME-Chen-Yu.pdf) and the [source archive](output/arxiv/AME-arXiv-source.zip) are provided separately. The archive name describes its format and does not imply an arXiv submission.

## What can be reproduced?

Run `python verify_release.py` after installing [the base requirements](requirements.txt). The script recomputes Table 2, panel C. For the remaining tables it checks that the released aggregate data render to the published LaTeX. Figure files are checked by hash. Keep the original line endings because the protocol hashes source bytes.

The full Appendix B audit uses [additional dependencies](requirements-paper.txt), the original frozen vector banks, the LoCoMo inputs, the QA response cache, the mechanism trace, and the archived main and replay directories. These data are not distributed here. The [full audit](paper/scripts/verify_paper_numbers.py) requires those files at their original paths. The offline repair experiment is independent of them.

Run service commands inside `service/` in a separate environment. Both implementations use the Python package name `ame`.
