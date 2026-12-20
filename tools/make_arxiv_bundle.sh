#!/usr/bin/env bash
# Build the arXiv source bundle of the named (non-anonymous) paper.
#   bash tools/make_arxiv_bundle.sh            -> dist/arxiv/arxiv_source.tar.gz (+ arxiv_check.pdf)
# The bundle holds one top-level file (main.tex = arxiv.tex flattened, results paths made local), the style files,
# a pre-built main.bbl, and only the tables/figures that the compile actually reads (found with pdflatex -recorder).
# Needs pdflatex and bibtex on PATH.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/dist/arxiv"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$OUT" "$STAGE/tables" "$STAGE/figures"

SRC="$ROOT/paper/acl"
cp "$SRC/acl.sty" "$SRC/acl_natbib.bst" "$SRC/references.bib" "$SRC/fig_overview.tex" "$STAGE/"
cp "$ROOT"/results/tables/*.tex "$STAGE/tables/"
cp "$ROOT"/results/figures/acl_fig*.pdf "$STAGE/figures/"
{ echo '\def\ARXIV{1}'
  sed 's#\\newcommand{\\resultsdir}{../../results}#\\newcommand{\\resultsdir}{.}#' "$SRC/main.tex"; } > "$STAGE/main.tex"
grep -q 'resultsdir}{.}' "$STAGE/main.tex" || { echo "resultsdir not rewritten" >&2; exit 1; }

cd "$STAGE"
pdflatex -interaction=nonstopmode -recorder main >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main >/dev/null
pdflatex -interaction=nonstopmode -recorder main >/dev/null
if grep -q 'Placeholder:' <(pdftotext main.pdf -); then echo "placeholder left in PDF" >&2; exit 1; fi
grep -q 'undefined' main.log && { echo "undefined references" >&2; exit 1; } || true

# keep only tables/figures that were read
for f in tables/* figures/*; do grep -q "INPUT ./$f\|INPUT $f" main.fls || rm "$f"; done
cp main.pdf "$OUT/arxiv_check.pdf"
rm -f main.aux main.log main.out main.blg main.fls main.pdf references.bib
tar -czf "$OUT/arxiv_source.tar.gz" main.tex main.bbl acl.sty acl_natbib.bst fig_overview.tex tables figures
echo "bundle: $OUT/arxiv_source.tar.gz"; tar -tzf "$OUT/arxiv_source.tar.gz"
