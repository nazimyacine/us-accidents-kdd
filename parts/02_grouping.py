# %% [markdown]
# ## 3. Data mining
#
# ### Query 1 (grouping): which states have the most accidents, once their population is taken into account?
# California, Texas and Florida are the most populated states, so they are expected to have the most accidents.
# Raw counts therefore mostly measure the size of a state. To compare states fairly, we **group the accidents
# by state** and join the **external population dataset** (US Census Bureau, 2020) to compute a rate per
# 100,000 inhabitants. We also look at the share of severe accidents in each state, and we highlight the state
# with the highest rate.

# %%
# Function: query_accidents_by_state
# Goal: group the accidents by state and compute the count, the rate per 100,000 inhabitants and the share
#       of severe accidents; draw a map of the states colored by the rate
# Input: df (pd.DataFrame, cleaned data from clean_data), pop_df (pd.DataFrame from load_population)
# Output: (pd.DataFrame, one row per state sorted by rate, highest first; plotly go.Figure, choropleth map)
#         the table's attrs hold "max_state" (state with the highest rate) and "national_rate"
def query_accidents_by_state(df, pop_df):
    # group by state: number of accidents and number of severe accidents (Severity 3 or 4)
    grouped = (df.assign(Severe=df["Severity"] >= 3)
                 .groupby("State")
                 .agg(Accidents=("ID", "size"), Severe_accidents=("Severe", "sum"))
                 .reset_index())

    # join the population; inner join: states without accidents in the data (Alaska, Hawaii) are left out
    res = grouped.merge(pop_df[["State", "State_Name", "Population"]], on="State", how="inner")

    # indicators
    res["Accidents_per_100k"] = (res["Accidents"] / res["Population"] * 100_000).round(2)
    res["Severe_share_%"] = (res["Severe_accidents"] / res["Accidents"] * 100).round(2)

    # sort from the highest rate to the lowest and flag the maximum
    res = res.sort_values("Accidents_per_100k", ascending=False).reset_index(drop=True)
    res.insert(0, "Rank", range(1, len(res) + 1))
    res["Highest_rate"] = res["Rank"] == 1
    res = res[["Rank", "State", "State_Name", "Accidents", "Population", "Accidents_per_100k",
               "Severe_accidents", "Severe_share_%", "Highest_rate"]]

    top = res.iloc[0]
    national_rate = res["Accidents"].sum() / res["Population"].sum() * 100_000  # reference: all states together
    res.attrs["max_state"] = top["State"]
    res.attrs["national_rate"] = round(national_rate, 2)

    # map of the states colored by the rate per 100,000 inhabitants
    fig = px.choropleth(
        res, locations="State", locationmode="USA-states", scope="usa",
        color="Accidents_per_100k", color_continuous_scale="Reds",
        hover_name="State_Name",
        hover_data={"State": False, "Accidents": ":,", "Population": ":,",
                    "Accidents_per_100k": ":.1f", "Severe_share_%": ":.1f"},
        labels={"Accidents_per_100k": "Accidents per<br>100,000 inhab.", "Severe_share_%": "Severe share (%)"},
    )
    # highlight the state with the highest rate with a marker and its name
    fig.add_trace(go.Scattergeo(
        locations=[top["State"]], locationmode="USA-states", mode="markers+text",
        marker=dict(symbol="star", size=16, color="black"),
        text=[f"{top['State_Name']}: {top['Accidents_per_100k']:.0f}"], textposition="bottom center",
        hoverinfo="skip", showlegend=False,
    ))
    fig.update_layout(
        title=f"Accidents per 100,000 inhabitants by state (sample 2016-2023). "
              f"Highest: {top['State_Name']} ({top['Accidents_per_100k']:.0f}), "
              f"all states: {national_rate:.0f}",
        margin=dict(l=0, r=0, t=50, b=0),
    )
    return res, fig


# %% [markdown]
# ### Indicators of Query 1 and how to read them
#
# - **Accidents**: number of accidents of the sample recorded in the state (grouping of the rows by `State`).
#   It mostly reflects the size of the state and how well its roads are covered by the traffic data sources.
# - **Population**: resident population of the state in 2020 (US Census Bureau, external dataset).
# - **Accidents_per_100k** (accidents per 100,000 inhabitants) = Accidents / Population x 100,000.
#   It answers "how many accidents of the sample for 100,000 people living in the state". A higher value means
#   more accidents relative to the population. The map is colored with this indicator (darker red = higher rate),
#   and the state with the highest rate is marked with a star.
#   **Warning:** the accidents come from a **sample** of 500,000 accidents out of about 7.7 million, over 7 years,
#   while the population is that of one year. The rate is therefore **not** a real number of accidents per
#   inhabitant per year: it is only meant to **compare the states with each other** (a state with twice the rate
#   has about twice as many recorded accidents for the same population).
#   The "all states" value in the title is the same rate for the whole country, a reference to tell whether a state is above or below average.
# - **Severe_accidents**: number of accidents with `Severity` 3 or 4 (strong impact on traffic).
# - **Severe_share_%** = Severe_accidents / Accidents x 100. It tells which part of a state's accidents are severe.
#   It does not depend on the population, so it can be read directly: 30% means that 3 accidents out of 10 in that state were severe.
# - **Rank** and **Highest_rate**: position of the state when sorted by rate; `Highest_rate` is True for the first state.
#
# Alaska and Hawaii are not in the accidents data, so they do not appear in the table and stay blank on the map.
#
# ### Interpretation
# - **South Carolina has the highest rate**: about 483 accidents of the sample per 100,000 inhabitants, more than
#   three times the rate of all states together (about 152). It is followed by **California** (about 286),
#   **Oregon** (about 273) and **Florida** (about 263).
# - Counting and rating do not give the same ranking. **Texas** is third by number of accidents (37,355) but only
#   18th by rate (about 128, below the national value): its many accidents are explained by its large population.
#   On the other hand, South Carolina and Oregon are not among the largest states but rank first and third.
# - The lowest rates are in rural states of the North (South Dakota, Vermont, Maine, North Dakota, New Mexico), with
#   fewer than 35 accidents per 100,000 inhabitants. Low rates are partly real (fewer cars, fewer large cities) and
#   partly due to the data collection: the traffic sources do not cover every state with the same density, so the
#   rate compares **recorded** accidents, not all accidents.
# - The **severe share** goes in the opposite direction: states with a high rate have a low severe share
#   (South Carolina about 12%, Oregon about 9%), while several states with a low rate have a high one (Georgia about 43%,
#   Rhode Island about 48%, Kentucky about 42%). A likely explanation is that, where coverage is weaker, mainly the
#   accidents that block the road are reported, so the share of severe ones is higher.
#
# The exact values are printed in the table above.

# %%
# Test block, only run with "python build_notebook.py --test --parts 00,01,02"
if RUN_PART_TESTS:
    _q1_df, _q1_fig = query_accidents_by_state(get_test_data(), load_population(POPULATION_PATH))
    print("State with the highest rate:", _q1_df.attrs["max_state"], "| all states:", _q1_df.attrs["national_rate"])
    display(_q1_df.head(10))
    _q1_fig.show()
