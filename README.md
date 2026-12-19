```text
 .--------------------------------------------------------------------.
 |  P O V E R T Y   P R E D I C T I O N   C H A L L E N G E           |
 |  world bank  x  drivendata  ::  nov 2025 - feb 2026                |
 '--------------------------------------------------------------------'
   survey  | hhid  | hsize | urban | educ_max | ... | cons_ppp17
  ---------+-------+-------+-------+----------+-----+------------
   100000  |  ...  |   4   |   1   |    3     | ... |   12.40
   200000  |  ...  |   6   |   0   |    1     | ... |    4.75
   400000  |  ...  |   5   |   0   |    2     | ... |     ??    <- this
```

my entry for the [Poverty Prediction Challenge](https://www.worldbank.org/en/topic/measuringpoverty/brief/poverty-prediction-challenge)
of the World Bank, hosted on DrivenData. i worked on it alone.


## the problem

poverty is measured from household surveys that ask what each family
spends. those surveys are expensive, so newer ones often skip the spending
part. the idea is to learn the link between spending and the simple
answers (house, water, education, what food they ate last week) on old
surveys, and use it to fill in the new ones.

- train: 3 surveys (100000, 200000, 300000), about 104,000 households,
  with daily spending per person in 2017 USD PPP (`cons_ppp17`).
- test: 3 newer surveys (400000, 500000, 600000), same questions, no
  spending.
- predict two things: the spending of every test household, and for each
  test survey the share of people below 19 poverty lines, from $3.17 to
  $27.37 a day.
- score (lower is better), as written in `src/oof_score.py`:
  0.9 x weighted MAPE of the poverty rates + 0.1 x MAPE of household
  spending. the poverty rates are 90% of the grade.


## the one decision that mattered

the test households come from surveys the model has never seen. a normal
random k-fold mixes households of the same survey into train and
validation, so it measures something easier than the real task.

so every model is validated by leaving one whole survey out:

    fold 1   train 200000 + 300000   validate 100000
    fold 2   train 100000 + 300000   validate 200000
    fold 3   train 100000 + 200000   validate 300000

the organisers' own write-up after the end has a title that says it:
[best within years, wrong across years](https://blogs.worldbank.org/en/opendata/best-within-years--wrong-across-years--lessons-from-a-global-pov).


## the pipeline

1. `notebooks/Data_processing.ipynb`: log of the spending target,
   "Unknown" category for missing categorical answers, median for missing
   numbers, label encoding, StandardScaler on the numeric columns, and
   food group features built from the 50 "ate this last week" columns
   (staples, meat, fish, dairy, vegetables, fruits, beverages, and the
   share of items eaten).
2. four models on the log target, each tuned with Optuna on the
   leave-one-survey-out folds:

       train_lightgbm.py   L2 loss, MAE for early stopping   50 trials
       train_xgboost.py    MAE loss                          50 trials
       train_catboost.py   MAE loss                          50 trials
       train_tabnet.py     attention network, MAE to stop    10 trials

3. `ensemble_and_submit.py`: weighted average of the four, each weight
   proportional to 1 / (its cross validation MAE). the poverty rate of a
   survey at a line is the sum of the weights of households below the
   line over the sum of all weights.
4. `oof_score.py`: the competition score on the training surveys, using
   only predictions from models that did not see that survey.


## results

leave-one-survey-out on the training data (`results/oof_validation_results.json`):

    competition score        0.1024
    poverty rates  wMAPE     0.0833
    household spending MAPE  0.2742   (100000: 0.280  200000: 0.273  300000: 0.270)

public leaderboard on 21 jan 2026, with all 3 weekly submissions used:

![leaderboard](results/leaderboard.png)


## run it

the data belongs to the competition and is not in this repo. get it from
DrivenData and put the csv files in `data/raw/`.

    pip install -r requirements.txt
    jupyter notebook notebooks/Data_processing.ipynb   # writes data/processed/
    python src/train_lightgbm.py
    python src/train_xgboost.py
    python src/train_catboost.py
    python src/train_tabnet.py
    python src/oof_score.py                            # results/oof_validation_results.json
    python src/ensemble_and_submit.py                  # submissions/submission.zip

the GPU is used when `nvidia-smi` is found, otherwise everything runs on
the CPU (slower, same result). all paths are in `src/config.py`.


## files

    notebooks/EDA.ipynb               first look at the data
    notebooks/Data_processing.ipynb   cleaning and features
    src/config.py                     paths and the GPU switch
    src/train_*.py                    one script per model
    src/oof_score.py                  the competition score on held-out surveys
    src/ensemble_and_submit.py        the final submission
    results/                          the numbers above and the leaderboard


## if i did it again

- the models learn household spending, but 90% of the score is poverty
  rates. training against the rates directly, or at least checking the
  rates per fold while tuning, would aim at the real target.


## license

GPL-3.0, see `LICENSE`.

```text
                              -- EOF --
```
