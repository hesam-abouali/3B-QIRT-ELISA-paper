<div align="center">

<h1>
  Dynamic Features of Continuous Hormone Profiles Distinguish Metabolic Phenotypes in Rat Models of Type 2 Diabetes<br>
  <br>
  Code and data analysis<br>
</h1>

</div>

![QIRT-ELISA schematic: blood is sampled continuously from a conscious lean Zucker rat and pumped through a micromixer, a DLD washing module and an optofluidic detection module. Quantum-dot beads report insulin, C-peptide and glucagon, shown as mean profiles of three rats over the 60 min after a glucose injection.](docs/qirt-elisa-schematic.png)

<sub> The rat shown in the schematic was created in BioRender. Abouali, H. (2027) https://BioRender.com/9mjh8ji</sub><br>
<sub> Shown microfluidic features, microchannels, and immunoassay components are not to scale. </sub>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)

## Overview

**QIRT-ELISA** (quantum dot–integrated real-time ELISA) continuously measured **insulin, C-peptide, and glucagon** in whole blood from conscious, freely moving rats.

- **Experiments:** (1) a **fed-state** experiment without a glucose challenge, and (2) a **glucose tolerance test (GTT)** after an overnight fast.
- **Cohort (*n* = 3 per strain, per experiment):** lean Zucker (**LZ**, healthy), obese Zucker (**OZ**, pre-diabetic), and Zucker diabetic fatty (**ZDF**, diabetic).
- **Analysis pipeline:** Builds calibrated concentration profiles for each experiment, computes dynamic features, and evaluates **81 combinations** (9 feature selectors × 9 classifiers) via nested leave-one-rat-out cross-validation (**nested LOO-CV**).

| Experiment | Recording | Analysis | Folder |
|---|---|---|---|
| Fed state | 0–30 minutes, every 2.5 minutes, conventional ELISA at 0 and 30 minutes | two-point ELISA calibration, feature extraction, classification of the three phenotypes | [`fed_state/`](fed_state/) |
| Glucose tolerance test (GTT) | -10–60 minutes, every 2.67 minutes, 4 samples before (-10 to 0) and 24 after a glucose injection (0 to 60 minutes); conventional ELISA at 0, 15, 30, 45, and 60 minutes | calibration to ELISA with a held-out ELISA check, feature extraction, classification of LZ against ZDF with the OZ rats in training only | [`gtt/`](gtt/) |


The peak areas behind the fluorescence signals and their normalized profiles are computed with the Streamlit app reported in this paper: [3B-QIRT-ELISA Peak Analyzer](https://github.com/hesam-abouali/3B-QIRT-ELISA).

---

## Repository layout

```
.
├── requirements.txt
├── docs/                   schematic at the top of this README
├── fed_state/              fed-state experiment
│   ├── data/               normalized profiles, ELISA values, and the results used in the paper
│   ├── src/                calibration, feature extraction, classification, permutation test, and SHAP values
│   ├── figures/            Fig. 2b–d and SI Figs. S13–S15, S17, S19, and S20
│   └── walkthrough.ipynb   the analysis step by step, with its results
├── gtt/                    glucose tolerance test (GTT)
│   ├── data/               normalized profiles, ELISA values, and the results used in the paper
│   ├── src/                calibration, held-out ELISA check, feature extraction, and classification
│   ├── figures/            Fig. 3b–c and SI Figs. S22–S29, S31, and S32
│   └── walkthrough.ipynb   the analysis step by step, with its results
└── phenotyping/            features that separate the phenotypes, from both experiments
    ├── data/               hormone family and type of each feature, and the downsampling results
    ├── src/                downsampling of the profiles to sparser sampling intervals, with the features recomputed
    ├── figures/            Fig. 4 and SI Figs. S33 and S34
    └── walkthrough.ipynb   the analysis step by step, with its results
```

## Quick start

With Python 3.13:

```bash
git clone https://github.com/hesam-abouali/3B-QIRT-ELISA-paper.git
cd 3B-QIRT-ELISA-paper
pip install -r requirements.txt
cd gtt
python src/calibrate.py
python src/extract_features.py
python src/summarize.py
cd ../phenotyping
python figures/fig4.py
```

---

## Citation

If you use this code or data, please cite:

> Abouali H, et al. Dynamic Features of Continuous Hormone Profiles Distinguish Metabolic Phenotypes in Rat Models of Type 2 Diabetes. Manuscript under preparation.


## Contact

For questions about the code and data:

**Hesam Abouali**\
Department of Electrical & Computer Engineering\
University of Waterloo, Waterloo, ON, Canada\
[[hesam.abouali@uwaterloo.ca](mailto:hesam.abouali@uwaterloo.ca)]

**Corresponding authors of the paper:**

**Jonathan D. Schertzer**\
Department of Biochemistry and Biomedical Sciences\
McMaster University, Hamilton, ON, Canada\
[[schertze@mcmaster.ca](mailto:schertze@mcmaster.ca)]

**Mahla Poudineh**\
Department of Chemical and Biomolecular Engineering, Tandon School of Engineering\
New York University, New York, NY, USA\
Department of Electrical & Computer Engineering\
University of Waterloo, Waterloo, ON, Canada\
[[mp7923@nyu.edu](mailto:mp7923@nyu.edu)]

## Acknowledgements

This research was supported by a Canadian Institutes of Health Research grant to Dr. Poudineh and Dr. Schertzer (202104PJT-461445-DOL-CENA-79527) and a Natural Sciences and Engineering Research Council of Canada grant to Dr. Ban (ALLRP 566333-21). Dr. Schertzer and Dr. Poudineh are Canada Research Chairs and acknowledge support from the Canada Research Chair program. <br>

**Gemini Neon** (Google) and **Claude Opus 5.5** (Anthropic) were used to help optimize, organize, document, and review the code in this repository and to check the reproducibility of the paper's results.

## License
MIT; see [LICENSE](LICENSE). The rat in the schematic (`docs/qirt-elisa-schematic.png`) is BioRender artwork: it is not covered by the MIT license, and its reuse follows BioRender's terms.
