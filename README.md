# General relativity admits a form of classical holography

**Christopher R. Brown**  
Preprint submitted to *Classical and Quantum Gravity*.

[Read the manuscript](CQG_Manuscript.pdf) · [Read the supplement](CQG_Supplement.pdf) · [Browse the Python programs](reproduction/) · [View the LaTeX source](Source/)

How much can an observer on a single sphere learn about the mass inside it? This paper studies two experiments in a static, spherically symmetric spacetime. The first tracks one electromagnetic mode as the positions of two conducting walls vary. The second keeps the observer on one sphere and records the response to a dipole pulse.

In the second experiment, the return signal determines the optical radius down to half the recording time in light-travel units. With zero radial pressure and zero cosmological constant, Einstein’s equations then determine the metric and enclosed mass over that interval. Section 5 shows why different interiors can give the same signal when the pressure is unconstrained.

## How much mass lies inside half the radius?

[![Two simulated returns begin with the same slope and then diverge. At half the wall radius, the recovered fractions of the total mass are 25% for inverse-radius density and 12.5% for uniform density.](Source/figure1a_1b.png)](Source/figure1a_1b.pdf)

**Figure 1.** Both interiors have the same total mass and outer radius. The simulated signals on the left lead to the mass profiles on the right. At half the outer radius, the first interior encloses one quarter of its total mass and the second encloses one eighth. The examples use noiseless, simulated measurements.

## Reproduce the calculations

Download the repository using **Code → Download ZIP** and extract it. The programs were tested with Python 3.12.16 and the versions listed in [requirements.txt](reproduction/requirements.txt). In a Python environment, open a terminal in the extracted repository and run these commands with assertions enabled.

```sh
cd reproduction
python -m pip install -r requirements.txt
python check_algebra.py --details
python make_table.py
python check_shooting.py
python fixed_wall.py
python figure.py
```

The first script checks the symbolic identities in Sections S1–S5. The next two reproduce Table I and compare two numerical methods described in Section S6. The fourth checks the reconstruction and resonance examples in Sections S7–S8. With 1,000 depth intervals, the recovered mass fractions at half the radius round to 0.2499995 and 0.1249994.

The last script generates Figure 1 from new simulations. It writes `Reconstruction.pdf` in the repository’s top folder, replacing any previous file with that name. The [original figure](Source/figure1a_1b.pdf) remains unchanged. Once the dependencies are installed, the programs run offline.

Section S7 compares mass errors at the same optical depth. The fractions at half the radius use interpolation in the inferred areal radius. These comparisons answer different questions.

## Compile the documents

Use a current TeX Live installation with PDF tagging support. From the [Source](Source/) folder, run the following commands, repeating each until the cross-references settle.

```sh
pdflatex Manuscript.tex
pdflatex Supplement.tex
```

Keep `figure1a_1b.pdf` beside `Manuscript.tex`. The [figure and table descriptions](Source/Alt_Text.txt) are also available as plain text.

## Citation and disclosure

Brown, Christopher R. (2026). *General relativity admits a form of classical holography*. Preprint.

Section 6 of the manuscript describes how the author used ChatGPT and Codex to explore derivations and counterexamples, assist with proofs, write and run verification programs, and draft and edit the paper. It also describes the checks performed on the calculations.
