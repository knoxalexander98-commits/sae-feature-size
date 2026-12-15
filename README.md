# Feature Size, Decoder Geometry, and Semantic Specificity in Sparse Autoencoders

Alexander Knox. Preprint, December 2026. PDF: [`paper/feature_size_preprint_arxiv.pdf`](paper/feature_size_preprint_arxiv.pdf).

This repository reproduces the figures and tables of the paper from frozen aggregate results. It does not include the activation pools, sampled arrays, model weights or the original extraction and training pipeline.

## Contents

- `preprint/manuscript.md`: manuscript source.
- `preprint/data/`: frozen aggregate results behind every displayed figure and table. `sources.json` records the SHA-256 of each original result file.
- `preprint/figures/`: rendered figures.
- `preprint/CONCENTRATION_AUDIT.md`: the audit behind withholding the output-concentration claims and the three-measure taxonomy. Their historical aggregates are kept for provenance only and are not current evidence.
- `preprint/prepare.py`: verifies the frozen data and regenerates figures and tables.
- `preprint/build_pdf.py`: builds the PDF.

## Rebuild

Requires Python 3.10+.

```sh
pip install numpy matplotlib reportlab pypdf pillow
python preprint/prepare.py
python preprint/build_pdf.py
```

The PDF is written to `output/pdf/feature_size_preprint_arxiv.pdf`.

## License

Code (`*.py`): MIT, see `LICENSE`. Manuscript, data and figures: CC BY 4.0, see `LICENSE-DATA`. Bundled DejaVu fonts: see `preprint/assets/fonts/LICENSE_DEJAVU`.
