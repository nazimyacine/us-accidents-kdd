# %% [markdown]
# ## 1. Data selection and understanding
#
# ### About the dataset
# **US Accidents (2016-2023)** is a countrywide dataset of traffic accidents in the United States, published on
# Kaggle (`sobhanmoosavi/us-accidents`) by Moosavi et al. The accidents were collected from traffic APIs
# (live traffic events reported by transport departments, police, traffic cameras and road sensors).
#
# - **One row = one traffic accident**, with where and when it happened, how much it disturbed the traffic
#   and the weather and road context at that moment.
# - **File used**: the official random sample of **500,000 accidents** (`US_Accidents_March23_sampled_500k.csv`,
#   46 columns) taken from the full dataset of about 7.7 million accidents. It is linked by the author from the
#   Kaggle page and keeps the same columns as the full file.
# - **Period**: from **January 2016 to March 2023**.
# - **Geography**: the contiguous United States (48 states and the District of Columbia; Alaska and Hawaii are not covered).
#
# The columns can be grouped into three dimensions:
#
# | Dimension | What it tells | Main columns |
# |---|---|---|
# | **Temporal** | when the accident happened | `Start_Time`, `End_Time`, `Sunrise_Sunset` (day or night) |
# | **Spatial** | where it happened | `Start_Lat`, `Start_Lng` (GPS position), `City`, `County`, `State`, `Zipcode`, `Street` |
# | **Analytical** | how serious it was and in which conditions | `Severity` (1 = small impact on traffic, 4 = big impact), weather (`Weather_Condition`, `Temperature(F)`, `Visibility(mi)`, `Precipitation(in)`, `Wind_Speed(mph)`), road features near the accident (`Junction`, `Traffic_Signal`, `Crossing`, `Stop`, ...) |
#
# Important: `Severity` measures the **impact on traffic** (how long the road was slowed down), not the number
# of injured people.

# %%
from IPython.display import display   # show tables nicely in the notebook

# columns that hold dates in the raw file (stored as text, parsed only for the summary and the cleaning)
RAW_DATE_COLUMNS = ["Start_Time", "End_Time", "Weather_Timestamp"]


# Function: load_data
# Goal: read the raw accidents file (CSV, or the zipped CSV: pandas unzips it on the fly)
# Input: file_path (str or Path)
# Output: pd.DataFrame with the raw data, one row per accident
def load_data(file_path):
    df = pd.read_csv(file_path, low_memory=False)  # low_memory=False: read the file in one block, stable column types
    return df


# %% [markdown]
# ### Summary of the raw data
# `summarize_data` is called on the **raw** data, before any cleaning, to decide what to clean. For every column it gives:
# - its **type** (number, text, boolean...);
# - the **number of missing values** and the **missing rate** (missing values / number of rows, in %);
#   a high rate means the column is often empty and is hard to use;
# - its **range**: minimum and maximum for numbers and dates; for text and boolean columns, the number of
#   distinct values and the most frequent ones.

# %%
# Function: summarize_data
# Goal: print and return a summary of a DataFrame (size, types, missing values, range of each variable)
# Input: df (pd.DataFrame, raw or cleaned data)
# Output: dict with keys "n_rows", "n_columns", "dtypes" (pd.Series), "missing" (pd.DataFrame),
#         "numeric_range" (pd.DataFrame), "date_range" (pd.DataFrame), "categorical" (pd.DataFrame)
def summarize_data(df):
    n_rows, n_cols = df.shape

    # type of each column
    dtypes = df.dtypes.astype(str)

    # missing values per column, as a count and as a percentage of the rows
    missing = pd.DataFrame({"missing": df.isna().sum(),
                            "missing_%": (df.isna().mean() * 100).round(2)})

    # numeric columns (booleans excluded): minimum, maximum and mean
    num_cols = [c for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    numeric_range = df[num_cols].agg(["min", "max", "mean"]).T.round(2)

    # date columns: already datetime, or raw text columns known to hold dates
    date_cols = [c for c in df.columns
                 if pd.api.types.is_datetime64_any_dtype(df[c]) or c in RAW_DATE_COLUMNS]
    date_rows = {}
    for c in date_cols:
        dates = pd.to_datetime(df[c], format="mixed", errors="coerce")  # some dates have fractions of seconds
        date_rows[c] = {"min": dates.min(), "max": dates.max()}
    date_range = pd.DataFrame(date_rows).T

    # text and boolean columns: number of distinct values and the 3 most frequent ones
    cat_cols = [c for c in df.columns if c not in num_cols and c not in date_cols]
    cat_rows = {}
    for c in cat_cols:
        counts = df[c].value_counts()
        top = ", ".join(f"{v} ({n:,})" for v, n in counts.head(3).items())
        cat_rows[c] = {"distinct_values": df[c].nunique(), "most_frequent (count)": top}
    categorical = pd.DataFrame(cat_rows).T

    # print the summary
    print(f"Rows: {n_rows:,}   Columns: {n_cols}")
    print("\nType and missing values of each column:")
    display(pd.concat([dtypes.rename("type"), missing], axis=1))
    print("Range of numeric columns:")
    display(numeric_range)
    print("Range of date columns:")
    display(date_range)
    print("Text and boolean columns:")
    display(categorical)

    return {"n_rows": n_rows, "n_columns": n_cols, "dtypes": dtypes, "missing": missing,
            "numeric_range": numeric_range, "date_range": date_range, "categorical": categorical}


# %% [markdown]
# ## 2. Pre-processing and transformation
#
# ### Columns kept and columns removed
# We keep only the columns used by the four queries. Each removed column is listed with the reason:
#
# | Removed column(s) | Reason |
# |---|---|
# | `End_Lat`, `End_Lng` | empty for about 44% of the accidents; the start position (`Start_Lat`, `Start_Lng`, never empty) is enough to place an accident |
# | `End_Time`, `Distance(mi)` | describe how long and how far the traffic was disturbed: this is already summarized by `Severity` |
# | `Country` | constant (always "US"), so it carries no information |
# | `Description` | free text written by the data provider, not usable without text mining (out of scope) |
# | `Source` | name of the traffic API that reported the accident: technical, not a property of the accident |
# | `Street`, `Zipcode` | too detailed for our analyses (thousands of distinct values); `City`, `County`, `State` and the GPS position are enough |
# | `Timezone`, `Airport_Code`, `Weather_Timestamp` | technical columns (time zone, weather station used, time of the weather report) |
# | `Wind_Chill(F)` | "felt" temperature, redundant with `Temperature(F)` and empty for about 26% of the rows |
# | `Humidity(%)`, `Pressure(in)`, `Wind_Direction` | weather details not used by our queries; temperature, visibility, precipitation, wind speed and the weather condition are kept |
# | `Civil_Twilight`, `Nautical_Twilight`, `Astronomical_Twilight` | three other definitions of day/night, redundant with `Sunrise_Sunset` |
#
# ### Rows removed
# - Rows whose `Start_Time` cannot be read as a date: without a date, the accident cannot be used in time-based analyses.
# - Rows without GPS coordinates (`Start_Lat` or `Start_Lng` empty): they cannot be placed on a map.
#
# In this sample neither case actually occurs (0 rows removed), but the filters protect the queries if the
# input file changes.
#
# ### Missing values kept on purpose
# Weather columns keep their missing values (for example `Precipitation(in)` is empty for about 28% of the rows).
# Filling them with an average would invent weather that was never measured; each query decides how to handle them.
#
# ### Outliers in the weather columns
# The raw summary shows impossible weather values (for example 207 °F or a wind of 822 mph): they are sensor or
# recording errors. We do **not** remove the accident (its date, place and severity are still correct): we only
# **replace the wrong weather value by a missing value**, so it does not distort averages and categories.
# The limits come from physical records in the contiguous United States:
#
# | Column | Valid range | Reason | Values set to missing |
# |---|---|---|---|
# | `Temperature(F)` | -70 to 134 °F | US records: 134 °F (Death Valley, 1913) and -70 °F (Montana, 1954) | 4 (-77.8, 140, 196, 207) |
# | `Wind_Speed(mph)` | 0 to 100 mph | a sustained wind above 100 mph is a major hurricane, roads would be closed | 7 (127 to 822.8) |
# | `Precipitation(in)` | 0 to 5 in per hour | rainfall above 5 inches in one hour is almost never observed; the file has a suspicious group of values close to 10 in | 29 |
#
# `Visibility(mi)` is a special case: most weather stations report at most **10 miles** (meaning "clear"),
# but about 2,000 rows have values from 11 to 130 miles reported by other stations. These are not errors,
# but the scale is not the same as the rest of the data, so we **cap visibility at 10 miles** to make all rows comparable.
#
# ### New columns (transformation)
# From `Start_Time` we create `Year`, `Month` (1-12), `Hour` (0-23) and `Weekday` (0 = Monday, 6 = Sunday),
# used to group the accidents in time.

# %%
# columns kept after cleaning (contract shared by every part of the notebook)
KEPT_COLUMNS = [
    "ID", "Severity", "Start_Time", "Start_Lat", "Start_Lng", "City", "County", "State",
    "Weather_Condition", "Temperature(F)", "Visibility(mi)", "Precipitation(in)", "Wind_Speed(mph)",
    "Sunrise_Sunset",
    "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit", "Railway", "Roundabout",
    "Station", "Stop", "Traffic_Calming", "Traffic_Signal", "Turning_Loop",
]

# physically possible range of the weather columns: values outside are recording errors (see the markdown above)
VALID_RANGES = {
    "Temperature(F)": (-70, 134),
    "Wind_Speed(mph)": (0, 100),
    "Precipitation(in)": (0, 5),
}
VISIBILITY_CAP = 10  # miles: maximum reported by most weather stations


# Function: clean_data
# Goal: keep the useful columns, fix their types, remove unusable rows, remove weather outliers
#       and add time columns
# Input: df (pd.DataFrame, raw data returned by load_data)
# Output: pd.DataFrame, cleaned data (KEPT_COLUMNS + Year, Month, Hour, Weekday)
def clean_data(df):
    out = df[KEPT_COLUMNS].copy()  # keep only the selected columns (removed ones are justified above)

    # dates: the file mixes "2019-06-12 10:10:56" and "2022-12-03 23:37:14.000000000", hence format="mixed";
    # errors="coerce" turns unreadable dates into NaT so they can be removed just below
    out["Start_Time"] = pd.to_datetime(out["Start_Time"], format="mixed", errors="coerce")

    # remove rows without a date or without GPS coordinates (see the markdown above)
    n_before = len(out)
    out = out.dropna(subset=["Start_Time", "Start_Lat", "Start_Lng"])
    print(f"clean_data: {n_before - len(out):,} rows removed (no date or no coordinates)")

    # types: severity as a small integer, road features as booleans
    out["Severity"] = out["Severity"].astype(int)
    bool_cols = KEPT_COLUMNS[KEPT_COLUMNS.index("Amenity"):]  # Amenity ... Turning_Loop
    out[bool_cols] = out[bool_cols].astype(bool)

    # weather outliers: replace impossible values by NaN (the accident itself is kept)
    for col, (low, high) in VALID_RANGES.items():
        wrong = (out[col] < low) | (out[col] > high)  # NaN compares as False, so missing values stay missing
        out.loc[wrong, col] = np.nan
        print(f"clean_data: {wrong.sum():,} values of {col} outside [{low}, {high}] set to missing")
    # visibility above 10 miles is brought back to the common scale of the weather stations
    n_capped = (out["Visibility(mi)"] > VISIBILITY_CAP).sum()
    out["Visibility(mi)"] = out["Visibility(mi)"].clip(upper=VISIBILITY_CAP)
    print(f"clean_data: {n_capped:,} values of Visibility(mi) capped at {VISIBILITY_CAP} miles")

    # new time columns derived from Start_Time
    out["Year"] = out["Start_Time"].dt.year
    out["Month"] = out["Start_Time"].dt.month
    out["Hour"] = out["Start_Time"].dt.hour
    out["Weekday"] = out["Start_Time"].dt.weekday  # 0 = Monday ... 6 = Sunday

    return out.reset_index(drop=True)


# %% [markdown]
# ### External dataset (bonus): population of each state
# To compare states of very different sizes, we use the **resident population of each state in 2020** published
# by the **US Census Bureau** (population estimates base of April 1, 2020, built from the 2020 Census;
# file `NST-EST2023-ALLDATA.csv`). It covers the 50 states and the District of Columbia.
# The file `data/external/us_state_population.csv` has three columns: `State` (2-letter code, the same code as
# in the accidents data, used to join both tables), `State_Name` and `Population`.

# %%
# Function: load_population
# Goal: read the population of each US state (external dataset, US Census Bureau 2020)
# Input: file_path (str or Path), CSV with columns State, State_Name, Population
# Output: pd.DataFrame with columns State (2-letter code), State_Name, Population (int)
def load_population(file_path):
    pop = pd.read_csv(file_path)
    pop["State"] = pop["State"].str.strip().str.upper()  # same format as the State column of the accidents
    pop["Population"] = pop["Population"].astype(int)
    return pop


# %%
# Test block, only run with "python build_notebook.py --test --parts 00,01"
if RUN_PART_TESTS:
    _raw = load_data(RAW_PATH)
    _summary = summarize_data(_raw)
    _clean = get_test_data()
    print(_clean.shape)
    print(_clean.dtypes)
    display(_clean.head())
    if POPULATION_PATH.exists():
        _pop = load_population(POPULATION_PATH)
        print(f"Population file: {len(_pop)} states, total {_pop['Population'].sum():,}")
