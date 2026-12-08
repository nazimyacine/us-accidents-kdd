# Data

## Main dataset: US Accidents (2016-2023)
- Source: Kaggle, https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
- File used: `US_Accidents_March23_sampled_500k.csv` (random sample of 500,000 accidents out of 7.7 million, 46 columns)
- License: CC BY-NC-SA 4.0. Authors: Moosavi et al., "A Countrywide Traffic Accident Dataset" (2019).

The 500k sample is not a file of the Kaggle page itself: the author links it from the dataset description
(Google Drive, `US_Accidents_March23_sampled_500k.zip`, 52 MB). It is versioned here as
`data/raw/US_Accidents_March23_sampled_500k.zip`; pandas reads the zipped CSV directly, no need to unzip.

## Processed file (versioned)
`data/processed/us_accidents_light.csv.gz`: same 500k rows, only the columns kept after cleaning.
It lets the notebook run right after `git clone`, without Kaggle.

## External dataset (bonus): US state population
`data/external/us_state_population.csv`, columns `State` (2-letter USPS code), `State_Name`, `Population`.
51 rows: the 50 states and the District of Columbia (Puerto Rico excluded, it is not in the accidents data).

- Source: US Census Bureau, Population Estimates Program, "Annual Estimates of the Resident Population for the
  United States, Regions, States, District of Columbia and Puerto Rico: April 1, 2020 to July 1, 2023" (Vintage 2023).
- File: https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/state/totals/NST-EST2023-ALLDATA.csv
  (documentation page: https://www.census.gov/data/tables/time-series/demo/popest/2020s-state-total.html)
- Column used: `ESTIMATESBASE2020`, the resident population on April 1, 2020, based on the 2020 Census
  (total for the 51 rows: 331,464,948). Rows kept: `SUMLEV = 40` (states), state code added from the FIPS code.

Used to turn raw accident counts into a rate per 100,000 inhabitants (Query 1).
