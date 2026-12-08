# %% [markdown]
# ## Main block: run the whole KDD process and launch the dashboard
#
# `main()` calls every function of the notebook in the KDD order:
# 1. **Selection**: load the raw data and summarize it (`load_data`, `summarize_data`).
# 2. **Pre-processing and transformation**: clean it (`clean_data`) and load the external dataset (`load_population`).
# 3. **Data mining**: the four queries.
# 4. **Interpretation and visualization**: show each result, export the static dashboard and launch the Dash app.
#
# If the Kaggle file is not in `data/raw/`, the light file of `data/processed/` (same 500,000 rows, cleaned columns)
# is used, so the notebook runs right after `git clone`.

# %%
import os                                     # read the environment variable that disables the live dashboard
from IPython.display import display           # show tables nicely in the notebook


# Function: main
# Goal: run every step of the project and launch the visualization prototype
# Input: launch_dashboard (bool, start the live Dash app), port (int, port of the Dash app)
# Output: (results dict, cleaned DataFrame, Dash app)
def main(launch_dashboard=True, port=8050):
    # Step 1: data collection and understanding
    data_path = RAW_PATH if RAW_PATH.exists() else PROCESSED_PATH
    print(f"Step 1. Loading {data_path}")
    raw = load_data(data_path)
    summarize_data(raw)

    # Step 2: cleaning, transformation and external dataset
    print("\nStep 2. Cleaning and enrichment")
    df = clean_data(raw)
    if data_path == RAW_PATH and not PROCESSED_PATH.exists():
        save_light_data(df, PROCESSED_PATH)   # keep a light copy for people who clone the repository
    population = load_population(POPULATION_PATH)
    print(f"Cleaned data: {df.shape[0]:,} rows, {df.shape[1]} columns")

    # Step 3: indicators construction (the four queries)
    print("\nStep 3. Queries")
    results = {
        "q1": query_accidents_by_state(df, population),
        "q2": query_pattern_mining(df),
        "q3": query_forecast(df),
        "q4": query_spatial_clustering(df),
    }

    # Step 4: show every result in the notebook
    for key, (res_df, fig) in results.items():
        print(f"\n{QUERY_INFO[key][0]}")
        display(main_table(key, res_df))
        fig.show()

    # Step 5: dashboard (static evidence + live app)
    html_path = export_dashboard_html(results, TEAM, DATASET_NAME, DASHBOARD_HTML_PATH, df)
    print(f"\nStatic dashboard written to {html_path}")
    app = build_dashboard(results, TEAM, DATASET_NAME, df)
    if launch_dashboard:
        app.run(jupyter_mode="inline", port=port)   # shows the app inside the notebook
    return results, df, app


# %%
# Main block
if __name__ == "__main__" and not RUN_PART_TESTS:
    # NO_DASHBOARD=1 is set by build_notebook.py, so the automatic build does not start a web server
    RESULTS, DF, APP = main(launch_dashboard=os.environ.get("NO_DASHBOARD") != "1")
