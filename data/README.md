# Data

## Main dataset: US Accidents (2016-2023)
- Source: Kaggle, https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
- File used: `US_Accidents_March23_sampled_500k.csv` (random sample of 500,000 accidents out of 7.7 million, 46 columns)
- License: CC BY-NC-SA 4.0. Authors: Moosavi et al., "A Countrywide Traffic Accident Dataset" (2019).

Download (not versioned, too large for GitHub):
```bash
pip install kaggle   # needs ~/.kaggle/kaggle.json
kaggle datasets download sobhanmoosavi/us-accidents -f US_Accidents_March23_sampled_500k.csv -p data/raw --unzip
```
or download the file by hand from the Kaggle page and put it in `data/raw/`.

## Processed file (versioned)
`data/processed/us_accidents_light.csv.gz`: same 500k rows, only the columns kept after cleaning.
It lets the notebook run right after `git clone`, without Kaggle.

## External dataset (bonus): US state population
`data/external/us_state_population.csv` with columns `State` (2-letter code) and `Population`.
Source: US Census Bureau, 2020 Census apportionment / state population estimates.
Used to turn raw accident counts into a rate per 100,000 inhabitants.
