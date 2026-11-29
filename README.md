# SYMBILIST

**Bidirectional Agreement-Anchored Phrase Recombination for Frozen Multilingual ASR**

Zhifan Pan, Maihemuti Maimaiti (corresponding author), Yingxiong Gao, Yinfeng Yu, and Aishan Wumaier.

[Paper (PDF)](paper/main.pdf) · [LaTeX source](manuscript/main.tex) · [Results by table and figure](docs/results.md) · [Rebuild and method guide](docs/reproducibility.md)

SYMBILIST takes scored N-best lists from frozen recognizers. It aligns the lists to two anchors, scores intact phrases in both views, then reconciles their disagreements. The primary two-source method uses adaptive agreement boundaries and a split/merge veto. Whole-sentence selection uses the same first-pass rankers but must return a complete input transcript.

Across three paired fits, phrase minus Whole macro WER was **−1.200 pp** on FLEURS-12 and **−0.886 pp** on Kathbath without refitting. Fixed blocks retained most of that gain; the corresponding adaptive-minus-fixed differences were **−0.028** and **+0.001 pp**. On seven target-adapted Common Voice languages the WER gain was smaller; zero-shot fusion did not beat Whole. These are results on the reported scopes, not a new blind evaluation.

The [primary and cross-architecture method code](src/agree_phrase_asr/adaptive.py), [prompt-weighted deferral rule](src/agree_phrase_asr/group_deferral.py), and [matched-input e-ROVER baseline](baselines/nbest_erover/) accompany the aggregate results. See the [implementation guide](docs/reproducibility.md) for training and evaluation boundaries. The earlier strict-agreement code and result archives are retained for comparison.

## Build the paper

Use a Python environment with NumPy, matplotlib and PyMuPDF, plus pdfLaTeX, BibTeX, latexmk and Poppler. With these installed:

```sh
bash scripts/build_paper.sh
```

The build regenerates all four tables and Figure 2 from aggregate results, checks key contrasts, verifies the Pixso figure embedded on page 2, and writes the complete six-page PDF to `paper/main.pdf`. It requires no speech data, model weights, GPU or network access. For the optional model and test dependencies, see [pyproject.toml](pyproject.toml).
