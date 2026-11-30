# Speech Emotion Recognition Beyond Static Acoustic Features

**Course:** Machine Learning mini-project · **Dataset:** RAVDESS (acted speech, 24 actors, 1,440 speech recordings)

## Research question
How well do handcrafted acoustic features generalize to **unseen speakers** in eight-class speech emotion recognition, and how do temporal dynamics and silence-trimming choices affect performance?

### Hypotheses
- **H1:** Adding temporal summary features (delta/delta-delta MFCC and energy dynamics) improves speaker-grouped macro-F1 over static features.
- **H2:** The silence-trimming threshold changes emotion recognition performance.
- **H3:** Results differ between grouped cross-validation and held-out actors; some emotions are consistently confused.


## Research Overview & Findings

### Experimental Overview

![Experimental overview](assets/01_experimental_overview.png)

### Iterative Research Process

![Research journey and results](assets/02_research_journey.png)

### Limitations & Conclusions

![Limitations and conclusions](assets/03_conclusions.png)


## Experimental protocol
- **Train / grouped CV:** actors 01–12; grouping by actor to prevent speaker leakage.
- **Validation:** actors 13–18; fixed speaker-disjoint model comparison.
- **Historical test:** actors 19–24. **Important caveat:** these actors' test results were inspected before the later V2 experiments. Therefore the V2 analysis cannot honestly present this as a pristine, untouched final test. Prefer training-speaker grouped CV and fixed validation for the V2 claims; any subsequent test comparisons must be explicitly labeled exploratory/historical.
- **Primary metric:** macro-F1. Also report balanced accuracy, per-class precision/recall/F1, confusion matrices, and fold-level variability.
- **Baselines:** simple linear models, including logistic regression, compared with SVM and tree ensembles.
- **Leakage control:** fit scalers, PCA, feature selection, and hyperparameter search **inside training folds** using sklearn pipelines. Never mix actors across folds.


## Notebook guide
| Notebook | Purpose |
|---|---|
| 01 | RAVDESS metadata, class balance, speaker structure |
| 02 | Waveforms, Fourier/STFT, mel, F0, silence examples |
| 03 | Static and enriched acoustic feature extraction, trimming variants |
| 04 | Grouped CV, model comparisons, ablations, candidate selection |
| 05 | Validation/test diagnostics, learning curves, errors and limitations |
| 06 | Paired ablation and research conclusions |
| 07 | SHAP/LIME interpretability **(separate Extra Trees analysis; not necessarily the frozen final model)** |



## Dataset & Reproducibility

### Data Availability

This project uses the RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset.

[Download RAVDESS project data](https://drive.google.com/drive/folders/1hKh4K0K_2L4z0EoAl1wtNxoENnwth2yV?usp=sharing)

The folder contains:

- `Audio_Speech_Actors_01-24.zip` — original speech recordings.
- `processed/ravdess_features.csv` — baseline acoustic features.
- `processed/ravdess_metadata.csv` — dataset metadata.
- `processed/ravdess_trimming_analysis.csv` — preprocessing analysis.
- `processed/ravdess_v2_delta_rmsdiff_20261104/` — enriched feature representations and trimming experiments.

### Reproduce in Google Colab

1. Create a project folder in Google Drive:

   `MyDrive/speech-emotion-recognition-project/`

2. Download the dataset and processed features from the link above, complying with the dataset licence.
3. Upload or open the project notebooks in Google Colab.
4. Install dependencies from `requirements.txt` or the notebook installation cells.
5. Configure the project directory:

```python
PROJECT_DIR = Path(
    "/content/drive/MyDrive/speech-emotion-recognition-project"
)
```

6. Verify the source audio and processed data paths.
7. Run notebooks **01 → 07** in numerical order.

**Reproducibility settings:** SEED = 42, fixed speaker splits, frozen configurations, and exported CSV/JSON/joblib artefacts.

**Note:** The notebooks use Google Drive-specific paths that must be adapted when running in a different environment.


**Note:** The current notebooks use Google Drive paths specific to the original development environment. These paths must be adapted before running the notebooks in a different environment.
