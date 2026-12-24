"""Build a minimal, reproducible typesetting archive from an explicit allowlist."""

import json
import re
import sys
import zipfile

if __package__:
    from .extract_paper_data import ROOT, _offline_guard, sha256_file
else:
    from extract_paper_data import ROOT, _offline_guard, sha256_file

PAPER = ROOT / "paper"
OUT = ROOT / "output/arxiv"
PDF = ROOT / "output/pdf/AME-Chen-Yu.pdf"
ZIP = OUT / "AME-arXiv-source.zip"
META = OUT / "arXiv-metadata.txt"
README = {"process": {"compiler": "pdflatex"}, "sources": [{"filename": "main.tex", "usage": "toplevel"}]}
SECRET = re.compile(
    rb"(?i)(?:sk-[a-z0-9_-]{15,}|authorization\s*:|bearer\s+[a-z0-9_.-]{12,}|(?:api[_-]?key|secret|password)\s*[:=]|https?://[^\s<>]+(?:/chat/completions|[?&](?:token|key)=)|-----BEGIN [A-Z ]*PRIVATE KEY)"
)


def sources():
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    names = [
        "main.tex",
        "main.bbl",
        "references.bib",
        *re.findall(r"\\input\{(tables/\w+\.tex)\}", tex),
        *re.findall(r"\\includegraphics\[[^\]]+\]\{(figures/\w+\.pdf)\}", tex),
    ]
    files = {name: (PAPER / name).read_bytes() for name in names}
    files["00README.json"] = (json.dumps(README, indent=2) + "\n").encode()
    if len(files) != 12 or any(SECRET.search(v) for v in files.values()):
        raise ValueError("unexpected source set or credential pattern")
    return files


def metadata():
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    title = re.search(r"\\newcommand\{\\paperTitle\}\{(.+)\}", tex)[1]
    abstract = tex.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0].strip().replace(r"\%", "%")
    pages = len(re.findall(rb"/Type\s*/Page\b", PDF.read_bytes()))
    if not pages:
        # pdfTeX may place page dictionaries in compressed object streams.
        import zlib

        for match in re.finditer(rb"stream\r?\n(.*?)\r?\n?endstream", PDF.read_bytes(), re.S):
            try:
                raw = zlib.decompress(match[1])
            except zlib.error:
                continue
            pages += len(re.findall(rb"/Type\s*/Page\b", raw))
    if not pages:
        raise ValueError("cannot count PDF pages")
    figures = tex.count(r"\includegraphics")
    tables = tex.count(r"\input{tables/")
    return (
        f"Title\n{title}\n\nAuthors\nChen Yu, ripeng qiu\n\nAbstract\n{abstract}\n\nComments\n"
        f"{pages} pages, {figures} figures, {tables} tables\n\nSuggested primary category\n"
        "cs.IR (Information Retrieval)\n\nPossible secondary category\ncs.CL (Computation and Language)\n"
    )


def main():
    sys.addaudithook(_offline_guard)
    OUT.mkdir(parents=True, exist_ok=True)
    files = sources()
    with zipfile.ZipFile(ZIP, "w") as z:
        for name, raw in files.items():
            z.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
    META.write_bytes(metadata().encode())
    print(metadata().split("Comments\n")[1].splitlines()[0], sha256_file(ZIP))


if __name__ == "__main__":
    main()
