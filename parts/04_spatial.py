# %% [markdown]
# ## Query 4 — Where are the accident hotspots?
#
# We cluster accident locations within one state. DBSCAN looks for dense
# neighborhoods using a distance of 2 km (eps) and at least 30 points in a
# neighborhood (min_samples, including the point itself). It joins connected
# dense neighborhoods and includes nearby border points. Locations outside
# these groups are called noise and appear in gray.
#
# We cap the input at 30,000 randomly sampled accidents per state with a fixed
# seed. This bounds the number of neighborhoods DBSCAN can store when the
# dashboard changes state. States below the cap use all available coordinates.

# %%
# Function: query_spatial_clustering
# Goal: identify dense accident locations in a state and map clusters and noise
# Input: df (pd.DataFrame), state (str), eps_km (float), min_samples and max_points (int)
# Output: tuple of a cluster summary DataFrame and a Plotly Figure
def query_spatial_clustering(df, state="CA", eps_km=2, min_samples=30, max_points=30000):
    from sklearn.cluster import DBSCAN

    state = state.strip().upper()
    coordinates = ["Start_Lat", "Start_Lng"]
    points = df.loc[
        df["State"].eq(state), [*coordinates, "City", "Severity"]
    ].dropna(subset=coordinates)  # Only accidents with a location can be mapped.
    if len(points) > max_points:
        points = points.sample(n=max_points, random_state=RANDOM_STATE)
    else:
        points = points.copy()

    if points.empty:
        points["cluster"] = pd.Series(dtype=int)
    else:
        # Haversine expects latitude and longitude in radians and an angular radius.
        radians = np.radians(points[coordinates].to_numpy())
        points["cluster"] = DBSCAN(
            eps=eps_km / 6371, min_samples=min_samples,
            metric="haversine", algorithm="ball_tree",
        ).fit_predict(radians)

    # Noise remains visible on the map and is excluded from the cluster summary.
    clustered = points.loc[points["cluster"].ge(0)].assign(
        severe=lambda rows: rows["Severity"].ge(3)
    )
    groups = clustered.groupby("cluster")
    summary = groups.agg(
        accidents=("Severity", "size"),
        center_lat=("Start_Lat", "mean"),
        center_lng=("Start_Lng", "mean"),
        mean_severity=("Severity", "mean"),
        severe_share=("severe", "mean"),
    )
    # Sort city counts so alphabetical order breaks ties consistently.
    city_counts = groups["City"].value_counts().rename("count").reset_index()
    top_cities = city_counts.sort_values(
        ["count", "City"], ascending=[False, True]
    ).drop_duplicates("cluster").set_index("cluster")["City"]
    summary.insert(3, "most_frequent_city", top_cities)
    summary = summary.sort_values("accidents", ascending=False, kind="stable").reset_index()

    points["map_cluster"] = "Cluster " + points["cluster"].astype(str)
    points.loc[points["cluster"].eq(-1), "map_cluster"] = "Noise"
    figure = px.scatter_map(
        points, lat="Start_Lat", lon="Start_Lng", color="map_cluster",
        color_discrete_map={"Noise": "#808080"},
        hover_data=["City", "Severity"], zoom=5, map_style="carto-positron",
        labels={"map_cluster": "Cluster"}, title=f"Accident hotspots in {state}",
    )
    figure.update_traces(marker={"size": 6, "opacity": 0.65})
    if points.empty:
        figure.add_annotation(text="No accident locations available", showarrow=False)
    return summary, figure


# %% [markdown]
# **Cluster** identifies a group on the map. **Accidents** counts the mapped
# incidents in the group. **Center latitude and longitude** are the averages
# of its coordinates. **Most frequent city** is the city name that occurs
# most in the cluster. **Mean severity** averages the recorded severity
# scores. **Severe share** is the fraction whose severity is at least 3.
#
# The largest groups are hotspots of recorded accidents in the analyzed
# sample. Compare severe shares to see whether clusters also differ in
# severity. Counts depend on sampling and reflect incident concentration,
# while estimating risk per trip would require traffic exposure data. In the
# California sample, the largest cluster contains 8,886 accidents, with
# Los Angeles as its most frequent city and a severe share of 23.6%.

# %%
if RUN_PART_TESTS:
    from time import perf_counter

    spatial_test_data = get_test_data()
    for spatial_state in ("CA", "WY"):
        spatial_start = perf_counter()
        spatial_summary, spatial_figure = query_spatial_clustering(
            spatial_test_data, state=spatial_state
        )
        print(f"{spatial_state} clustering: {perf_counter() - spatial_start:.2f} s")
        mapped_count = sum(len(trace.lat) for trace in spatial_figure.data)
        noise_count = mapped_count - spatial_summary["accidents"].sum()
        print(f"{spatial_state}: {len(spatial_summary)} clusters, "
              f"{mapped_count:,} mapped points, {noise_count:,} noise points")
        print(spatial_summary.head(10).to_string(index=False))
