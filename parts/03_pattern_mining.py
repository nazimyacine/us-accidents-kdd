# %% [markdown]
# ## Query 2 — What conditions occur together in severe accidents?
#
# Each accident is a basket of items. Weather reports are grouped by their
# main condition into Clear, Cloudy, Rain, Snow, Fog, Thunderstorm or Other.
# Thunderstorms take precedence over rain, and frozen precipitation (including
# sleet and hail) takes precedence over rain in mixed reports. Mist and haze
# count as Fog, while missing and unmatched reports count as Other.
# Daylight and hour bands use separate labels, so daylight status and the
# 00:00–06:00 night band can both appear in a basket.

# %%
# Function: build_transactions
# Goal: turn accidents into readable baskets for frequent pattern mining
# Input: df (pd.DataFrame), cleaned accidents
# Output: list of lists of str, one basket per accident
def build_transactions(df):
    weather = df["Weather_Condition"].str.lower()
    categories = {
        "Thunderstorm": r"thunder|t-storm",
        "Snow": r"snow|sleet|hail|ice|freezing",
        "Rain": r"rain|drizzle|shower",
        "Fog": r"fog|mist|haze",
        "Cloudy": r"cloud|overcast",
        "Clear": r"clear|fair|sunny",
    }
    # The first matching condition determines the category.
    weather_items = np.select(
        [weather.str.contains(pattern, na=False).to_numpy(dtype=bool)
         for pattern in categories.values()],
        list(categories),
        default="Other",
    )
    hour_items = pd.cut(
        df["Hour"], bins=[0, 6, 10, 16, 20, 24], right=False,
        labels=["Night", "Morning rush", "Midday", "Evening rush", "Late"],
    )
    daylight_items = df["Sunrise_Sunset"].map({"Day": "Daylight: Day", "Night": "Daylight: Night"})
    baskets = [[item] for item in weather_items]
    for items in (daylight_items, hour_items):
        for basket, item in zip(baskets, items):
            if pd.notna(item):
                basket.append(item)

    road_features = [
        "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit",
        "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming",
        "Traffic_Signal", "Turning_Loop",
    ]
    # A basket records only present road features and the severe outcome.
    for feature in road_features:
        for index in np.flatnonzero(df[feature].eq(True).fillna(False)):
            baskets[index].append(feature)
    for index in np.flatnonzero(df["Severity"].ge(3).fillna(False)):
        baskets[index].append("Severe")
    return baskets


# Function: query_pattern_mining
# Goal: mine frequent rules predicting the Severe item and plot the ten highest lifts
# Input: df (pd.DataFrame), min_support and min_confidence (float fractions)
# Output: tuple of a sorted rules DataFrame and a Plotly Figure
def query_pattern_mining(df, min_support=0.01, min_confidence=0.21):
    from mlxtend.frequent_patterns import association_rules, fpgrowth
    from mlxtend.preprocessing import TransactionEncoder

    columns = ["antecedents", "consequents", "support", "confidence", "lift"]
    rules = pd.DataFrame(columns=columns)
    if not df.empty:
        baskets = build_transactions(df)
        encoder = TransactionEncoder().fit(baskets)
        # Sparse Boolean columns keep the transaction matrix compact.
        encoded = pd.DataFrame.sparse.from_spmatrix(
            encoder.transform(baskets, sparse=True), columns=encoder.columns_
        )
        itemsets = fpgrowth(encoded, min_support=min_support, use_colnames=True)
        if itemsets["itemsets"].map(len).ge(2).any():
            # Convert NumPy string scalars for mlxtend versions that treat them as integers.
            itemsets["itemsets"] = itemsets["itemsets"].map(
                lambda items: frozenset(map(str, items))
            )
            candidates = association_rules(
                itemsets, metric="confidence", min_threshold=min_confidence
            )
            # Keep only rules that predict the severe outcome on its own.
            rules = candidates.loc[candidates["consequents"].map(lambda items: items == {"Severe"}), columns]
            rules = rules.sort_values("lift", ascending=False, kind="stable").reset_index(drop=True)

    top = rules.head(10).copy()
    top["conditions"] = top["antecedents"].map(lambda items: " + ".join(sorted(items)))
    figure = px.bar(
        top, x="lift", y="conditions", orientation="h",
        hover_data={"support": ":.2%", "confidence": ":.2%", "lift": ":.2f"},
        labels={"conditions": "Conditions", "lift": "Lift"},
        title="Top rules for severe accidents",
    )
    figure.update_yaxes(autorange="reversed")
    if top.empty:
        figure.add_annotation(text="No severe rules meet these thresholds", showarrow=False)
    return rules, figure


# %% [markdown]
# **Support** is the share of all accidents that have both the conditions and
# the severe outcome. **Confidence** is the share of accidents with those
# conditions that are severe. **Lift** divides confidence by the overall share
# of severe accidents (about 20% in this dataset). A lift above 1 means severe
# accidents occur more often with those conditions than in the data overall.
# In the 500,000-accident sample, junctions in daylight account for 1.38% of
# all accidents when the outcome is severe (support). Among all junction
# accidents in daylight, 27.98% are severe (confidence). That is 1.43 times
# the overall severe rate of 19.52% (lift).
#
# At 1% minimum support, 30% minimum confidence returned no severe rules.
# Keeping support at 1% and lowering confidence to 21% yields 14 rules.
# This cutoff gives the chart ten rules and keeps confidence above the
# overall severe rate in this sample.
# These rules describe associations in the sample.

# %%
if RUN_PART_TESTS:
    from time import perf_counter

    pattern_test_data = get_test_data()
    pattern_start = perf_counter()
    pattern_rules, pattern_figure = query_pattern_mining(pattern_test_data)
    print(f"Pattern mining: {perf_counter() - pattern_start:.2f} s")
    print(f"Severe baseline: {pattern_test_data['Severity'].ge(3).mean():.2%}")
    pattern_top = pattern_rules.head(10).copy()
    for item_column in ("antecedents", "consequents"):
        pattern_top[item_column] = pattern_top[item_column].map(
            lambda items: " + ".join(sorted(items))
        )
    print(f"Severe rules: {len(pattern_rules)}")
    print(pattern_top.to_string(index=False))
