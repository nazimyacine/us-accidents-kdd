# US Accidents (2016-2023): KDD analysis and Dash dashboard

Final project of the **Programming for Data Science** course (ESILV, A4).

**Team:** Nazim BOUGADOUM (team head), Akihito RAFFIN, Baptiste MARSEILLE
**Dataset:** [US Accidents (2016-2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents), 500k sample
**External dataset (bonus):** US state population (US Census Bureau)

## Goal
Apply the Knowledge Discovery in Databases (KDD) process to a multidimensional dataset
(when, where and how car accidents happen in the US) and present the results in a dashboard.

| Dimension | Columns |
|---|---|
| Temporal | `Start_Time` (year, month, hour, weekday) |
| Spatial | `Start_Lat`, `Start_Lng`, `State`, `County`, `City` |
| Analytical | `Severity`, weather (`Weather_Condition`, `Visibility(mi)`...), road features (`Junction`, `Traffic_Signal`...) |

## The four queries
1. **Grouping:** accidents per state, raw and per 100,000 inhabitants.
2. **Frequent pattern mining:** which combinations of weather, light and road features go with severe accidents.
3. **Temporal forecasting:** monthly number of accidents and a 12-month forecast.
4. **Spatial clustering:** accident hotspots found with DBSCAN.

## Repository layout
```
parts/                 notebook sources, one file per part (jupytext percent format)
build_notebook.py      assembles parts/ into Bougadoum_notebook.ipynb and runs it
Bougadoum_notebook.ipynb   final notebook (generated)
data/                  see data/README.md
deliverables/          dashboard HTML export, slides PDF
```

## How to run
```bash
pip install -r requirements.txt
python build_notebook.py          # builds and runs the full notebook
```
Or open `Bougadoum_notebook.ipynb` in Jupyter and run all cells: `main()` runs every step
and launches the Dash dashboard.

## Results
To be completed.
