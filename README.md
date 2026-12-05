# Classifying Sitting vs. Lying Down from Phone and Watch Sensors

**Live site:** https://mianbao004.github.io/extrasensory-sensor-classifier/

This is my DSC 80 final project at UCSD, by Gloria Lee. It uses the [ExtraSensory dataset](https://extrasensory.ucsd.edu/).

## Question

**Which smartphone and smartwatch sensors best distinguish between lying down and sitting?**

Both postures are stationary, so motion alone struggles to separate them. Knowing which sensor captures the difference tells a product team whether a phone is enough or whether a smartwatch is needed. This matters for applications such as sleep tracking, fall detection and sedentary reminders.

## Data

**Download:** The dataset is available at https://extrasensory.ucsd.edu/. This project uses the primary data file `ExtraSensory.per_uuid_features_labels.zip` (about 225 MB, containing 60 per-user CSVs). Place the zip in the repo root to run `template.ipynb`.

I used a random sample of 10 of the 60 ExtraSensory users, which gave 54,032 one-minute rows. I averaged each person's rows into 12,842 five-minute windows, and 8,159 of those windows are "pure" lying or sitting windows used for testing and modeling. I kept only the motion sensors, which are the phone accelerometer, the phone gyroscope and the watch accelerometer. Before averaging, I added a missingness flag for each sensor so that gaps in the data would not be hidden.

## Key Findings

- **Phone orientation barely helps.** The phone lies flat in 92% of lying windows and 71% of sitting windows. A phone on a desk looks like a phone on a bed.
- **Wrist movement separates them well.** Median watch acceleration is 28.9 milli-g higher while sitting (permutation test, p < 0.001). The effect holds within 7 of 8 individual users (sign test, p = 0.035) and within every time-of-day bin.
- **Time of day is a strong clue.** Over 90% of pure windows from 1am to 7am are lying.
- **Watch data is often missing.** The watch recorded nothing in about 38% of windows, mostly at night when people take it off. This missingness depends on the hour of day (TVD = 0.238, p < 0.001), but it does not depend on phone gyroscope missingness (p = 0.162).

## Models

I split the training and test sets **by person**, with 7 users for training and 3 held-out users for testing. This keeps near-duplicate windows from the same person from leaking across the split. I used **balanced accuracy** as the metric because about 59% of windows are sitting, so plain accuracy would reward a model that always guesses "sitting."

| Model | Features | Test balanced accuracy |
|---|---|---|
| Baseline: logistic regression | Phone orientation (mean x, y, z) | 0.467 |
| Final: random forest | All motion sensors + phone flatness, cyclic hour, watch-missing flag | **0.852** |

I tuned `max_depth` and `min_samples_leaf` using `GroupKFold` cross-validation, and the best cross-validation score was 0.762 ± 0.082. A realistic expectation for a brand-new person is about 0.76, because the 3 test users turned out to be easier than average.

## Which Sensors Matter? (Ablation)

I retrained and re-tuned the model separately for each sensor group, then evaluated each version on windows where the watch was worn.

| Sensors | CV | Test |
|---|---|---|
| Phone only | 0.57 | 0.68 |
| Watch only | 0.82 | 0.77 |
| Phone + watch | 0.82 | 0.77 |

**Conclusion:** The watch accelerometer carries almost all of the signal. Adding the phone adds nothing, and the phone alone is close to guessing. To tell lying from sitting, the watch is necessary.

## Fairness

I tested whether the model performs worse when the watch is missing. The difference in balanced accuracy (watch present minus watch missing) was -0.008, with a p-value of 0.712. There is no evidence that the model is unfair to windows without watch data. Without the watch, the model falls back on the phone sensors and the time of day.

## Repository Contents

- `index.html` is the full write-up, which is served by GitHub Pages.
- `assets/` contains the interactive Plotly charts embedded in the site.
- `template.ipynb` is the analysis notebook.
- `dsc80_utils.py` contains the course helper functions.
