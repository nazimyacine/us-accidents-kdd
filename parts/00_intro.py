# %% [markdown]
# # US Accidents (2016-2023): a KDD analysis and dashboard
# **Programming for Data Science, final project (ESILV)**
#
# ## Team members and GitHub link
# - Nazim, BOUGADOUM (team head)
# - Akihito, TODO_FAMILY_NAME (team member)
# - Baptiste, TODO_FAMILY_NAME (team member)
#
# GitHub repository: https://github.com/nazimyacine/us-accidents-kdd
#
# ## Project outline (KDD process)
# 1. **Selection and understanding**: load the data and summarize it.
# 2. **Pre-processing and transformation**: clean, type and enrich the data.
# 3. **Data mining**: four queries (grouping, frequent pattern mining, forecasting, spatial clustering).
# 4. **Interpretation**: every indicator is explained in a markdown cell.
# 5. **Visualization prototype**: a Dash dashboard launched from `main()`.

# %%
# Import libraries
import warnings                      # silence noisy library warnings in the final notebook
from pathlib import Path             # portable file paths

import numpy as np                   # numerical computing
import pandas as pd                  # tabular data manipulation
import plotly.express as px          # quick interactive charts
import plotly.graph_objects as go    # low-level interactive charts (used in the dashboard)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)

# %%
# Global constants shared by every part of the notebook
TEAM = ["Nazim BOUGADOUM (team head)", "Akihito TODO_FAMILY_NAME", "Baptiste TODO_FAMILY_NAME"]
DATASET_NAME = "US Accidents (2016-2023), Kaggle: sobhanmoosavi/us-accidents, 500k sample"
GITHUB_URL = "https://github.com/nazimyacine/us-accidents-kdd"

RAW_PATH = Path("data/raw/US_Accidents_March23_sampled_500k.csv")      # Kaggle file (not in git)
PROCESSED_PATH = Path("data/processed/us_accidents_light.csv.gz")        # light version (in git)
POPULATION_PATH = Path("data/external/us_state_population.csv")          # external dataset (bonus)
DASHBOARD_HTML_PATH = Path("deliverables/Bougadoum_dashboard.html")      # dashboard evidence

RANDOM_STATE = 42                    # fixed seed so every run gives the same results
RUN_PART_TESTS = False               # True only when a member tests their own part

_TEST_DATA = None


# Function: get_test_data
# Goal: load and clean the data once, for the test blocks of each part (development only)
# Input: none
# Output: cleaned pd.DataFrame (cached after the first call)
def get_test_data():
    global _TEST_DATA
    if _TEST_DATA is None:
        # use the light file if it exists, otherwise the raw Kaggle file
        path = PROCESSED_PATH if PROCESSED_PATH.exists() else RAW_PATH
        _TEST_DATA = clean_data(load_data(path))  # functions defined in part 01
    return _TEST_DATA
