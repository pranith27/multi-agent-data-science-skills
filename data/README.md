# Data

Raw files live in `data/raw/` and are never edited after download. The
loader (`src/data.py`) downloads them if missing, hashes them, removes exact
duplicate rows (counted in each `data_profile.json`), and splits stratified
before any fitted statistic exists.

## Titanic

- File: `data/raw/titanic.csv` (891 passengers, 12 columns).
- Task: predict `Survived` from passenger characteristics.
- Source: Kaggle Titanic competition training file, mirrored at
  https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv
- License: public benchmark dataset distributed for education and
  competition use; the underlying passenger records are historical.

## Adult Income

- Files: `data/raw/adult.data`, `data/raw/adult.test`, and the parsed
  combined copy `data/raw/adult.csv`.
- Task: predict whether income is `>50K` from 1994 Census attributes.
- Source: UCI Machine Learning Repository, Adult dataset.
  https://archive.ics.uci.edu/dataset/2/adult
- Citation: Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine
  Learning Repository. https://doi.org/10.24432/C5XW20
- License: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Handling notes: `?` is the documented missing-value code and is relabelled
  as missing row by row. `adult.data` and `adult.test` are combined, exact
  duplicates removed, and then this project makes its own stratified
  80/20 split with seed 42, so the hold-out is honest under this project's
  protocol and no row appears on both sides.
