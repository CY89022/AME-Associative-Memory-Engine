# AME · Associative Memory Engine

[**Read the paper (PDF)**](output/pdf/AME-Chen-Yu.pdf) · [中文全文](paper/manuscript_zh.md) · [中文首页](README.zh-CN.md) · [LaTeX](paper/main.tex) · [Cite](CITATION.cff)

**Immutable Provenance, Windowed Abelian Statistics, and Indexed Counterfactual Rediscovery for Retractable Long-Term Agent Memory**

Chen Yu · ripeng qiu · December 2026 · Preprint

## What should an agent remember after a retraction?

Two records assign the same device alias to different machines. A ticket mentions only the alias. The agent links it to the stronger record. When someone withdraws that record, deleting the link leaves the ticket unresolved, even though the other record still identifies a machine.

AME indexes candidate declarations when a mention arrives. On retraction, it revisits mentions that lost their winning declaration, selects the best surviving candidate, and moves each contribution at its original timestamp. Fixed candidate windows and independent rankings are essential. Appendix A gives counterexamples where local repair needs additional dependencies.

![AME stores source events, indexes entity mentions, tracks revisions and windowed statistics, and repairs affected links after a retraction.](paper/figures/fig1_architecture.png)

## How much of the stream must be read again?

Each of 120 controlled streams contained 512 positions. After each of three deletions, we compared the bindings, active edge sums, and top four edges with a full rebuild.

| Repair method | Exact after all three deletions | Median positions reread on the first deletion |
| --- | ---: | ---: |
| Remove affected links only | 0/120 | 0.00% |
| Scan candidate windows | 120/120 | 11.23% |
| Use the reverse index | **120/120** | **2.34%** |

The reread fraction counts distinct live positions. It excludes index lookups and does not measure elapsed time. [Table 2](paper/tables/tab_state_repair.tex) gives the full comparison.

**Retrieval remains a separate challenge.** With a four-node budget, diffusion and local chain assembly recovered 240 of 288 synthetic evidence chains, including 25 of 72 post-retraction queries. On 24 multi-hop LoCoMo questions, each of four methods recovered only four chains. The QA scores in [Table 3](paper/tables/tab_llm_fmr.tex) use deterministic rules without independent human review.

## Reproduce the repair experiment

Use Python 3.13 in a fresh virtual environment. Run these commands from the repository root.

~~~sh
python -m pip install -r requirements.txt
python verify_release.py
python -m pytest -q
~~~

The [verification script](verify_release.py) regenerates all 120 streams, compares the complete repair summary with the published metrics, checks the locked sources and figures, and regenerates the three LaTeX tables. It runs offline without a database or API key. One additional graph test needs a frozen vector bank and skips when it is absent.

## Research materials

- [Paper sources](paper/) and [typesetting archive](output/arxiv/AME-arXiv-source.zip) include the bibliography, figures, and tables.
- [Research guide](map.md) maps the paper to the implementation, protocol, metrics, and build instructions. Full retrieval and QA replay requires data excluded from this release.
- [Local memory service](service/README.md) provides a separate FastAPI and PostgreSQL implementation. Its default hybrid retrieval differs from the Unified V4 research experiments.

## Citation and license

Use the [BibTeX entry](paper/citation.bib) or [GitHub citation metadata](CITATION.cff) to cite the preprint. The code is available under [GNU AGPL v3.0](LICENSE).
