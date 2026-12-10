# %% [markdown]
# ## Visualization prototype: Dash dashboard
#
# The dashboard gathers the four queries in one page:
# - a header with the project title, the dataset name, the team members and the GitHub link;
# - key figures of the dataset (number of accidents, period covered, number of states, share of severe accidents);
# - one tab per query, with its chart, its main table and a short "how to read" text;
# - in the spatial tab, a drop-down list to choose the state: the clustering is recomputed for that state.
#
# Because a live Dash app cannot be opened from a file, `export_dashboard_html` also writes a static HTML copy
# (`deliverables/Bougadoum_dashboard.html`) with the same charts and tables, as evidence that the dashboard works.

# %%
from dash import Dash, Input, Output, dash_table, dcc, html   # Dash components

# short texts shown under each tab title (what the query answers and how to read it)
QUERY_INFO = {
    "q1": ("Query 1: accidents per state",
           "Number of accidents per state and rate per 100,000 inhabitants (external dataset: US Census). "
           "The rate lets us compare states of different sizes."),
    "q2": ("Query 2: what goes with severe accidents? (frequent pattern mining)",
           "Association rules found with FP-Growth. Lift > 1 means the combination of conditions is found "
           "more often with a severe accident than on average."),
    "q3": ("Query 3: monthly accidents and forecast",
           "Monthly number of accidents and 12-month forecast with a 95% interval. The table compares the "
           "models on the last 12 months hidden during training (lower error is better)."),
    "q4": ("Query 4: accident hotspots (spatial clustering)",
           "DBSCAN groups accidents that are close to each other. Each color is a hotspot, grey points are isolated accidents."),
}


# Function: table_for_display
# Goal: make a result table readable in the dashboard (sets of items to text, rounded numbers, first rows only)
# Input: df (pd.DataFrame), max_rows (int)
# Output: pd.DataFrame with only text and numbers
def table_for_display(df, max_rows=10):
    out = df.head(max_rows).copy()
    for col in out.columns:
        if out[col].map(lambda v: isinstance(v, (set, frozenset, list, tuple))).any():
            out[col] = out[col].map(lambda v: ", ".join(sorted(map(str, v))))   # {"Rain", "Night"} -> "Night, Rain"
        elif pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m")                             # dates as year-month
        elif pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(3)
    return out


# Function: main_table
# Goal: choose the table to show for each query (Query 3 shows the model comparison)
# Input: key (str, "q1" to "q4"), df (pd.DataFrame returned by the query)
# Output: pd.DataFrame ready to display
def main_table(key, df):
    if key == "q3" and "metrics" in df.attrs:
        return df.attrs["metrics"]
    return table_for_display(df)


# Function: dataset_kpis
# Goal: compute the key figures shown at the top of the dashboard
# Input: df (pd.DataFrame, cleaned)
# Output: list of (label, value) tuples
def dataset_kpis(df):
    return [
        ("Accidents (sample)", f"{len(df):,}"),
        ("Period", f"{df['Start_Time'].min():%b %Y} to {df['Start_Time'].max():%b %Y}"),
        ("States", f"{df['State'].nunique()}"),
        ("Severe accidents (severity 3-4)", f"{(df['Severity'] >= 3).mean():.1%}"),
    ]


# Function: kpi_cards
# Goal: build the row of key figure boxes
# Input: kpis (list of (label, value))
# Output: dash html.Div
def kpi_cards(kpis):
    card_style = {"flex": "1", "padding": "12px 16px", "border": "1px solid #e3e6ea",
                  "borderRadius": "8px", "background": "#f8f9fb"}
    return html.Div([html.Div([html.Div(label, style={"fontSize": "13px", "color": "#5b6470"}),
                               html.Div(value, style={"fontSize": "22px", "fontWeight": "600"})],
                              style=card_style) for label, value in kpis],
                    style={"display": "flex", "gap": "12px", "margin": "16px 0"})


# Function: data_table
# Goal: turn a DataFrame into an interactive Dash table
# Input: df (pd.DataFrame)
# Output: dash_table.DataTable
def data_table(df):
    # Dash announces that DataTable will move out of Dash in a future major version (replacement: dash-ag-grid).
    # It works with the installed version, so we hide only this DeprecationWarning instead of adding a dependency.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return dash_table.DataTable(data=df.to_dict("records"),
                                    columns=[{"name": str(c), "id": str(c)} for c in df.columns],
                                    style_table={"overflowX": "auto"}, page_size=10,
                                    style_cell={"fontFamily": "sans-serif", "fontSize": "13px", "padding": "4px 8px"},
                                    style_header={"fontWeight": "600", "background": "#eef1f5"})


# Function: build_dashboard
# Goal: create the Dash application that shows the four queries
# Input: results (dict "q1".."q4" -> (DataFrame, Figure)), team (list of str), dataset_name (str),
#        df (pd.DataFrame, cleaned data, optional: enables the key figures and the state selector of Query 4)
# Output: dash.Dash application (launch it with app.run())
def build_dashboard(results, team, dataset_name, df=None):
    app = Dash(__name__)
    tabs = []
    for key in ["q1", "q2", "q3", "q4"]:
        title, text = QUERY_INFO[key]
        res_df, fig = results[key]
        children = [html.H3(title), html.P(text)]
        if key == "q4" and df is not None:
            # interactive part: choose the state, the clustering is recomputed by the callback below
            states = df["State"].value_counts().index.tolist()          # most frequent states first
            children.append(dcc.Dropdown(id="q4-state", options=states, value=states[0], clearable=False,
                                         style={"width": "200px"}))
            children.append(dcc.Loading(html.Div(id="q4-content", children=[dcc.Graph(figure=fig),
                                                                             data_table(main_table(key, res_df))])))
        else:
            children += [dcc.Graph(figure=fig), data_table(main_table(key, res_df))]
        tabs.append(dcc.Tab(label=title.split(":")[0], children=html.Div(children, style={"padding": "12px"})))

    header = [html.H1("US Accidents (2016-2023): when, where and how", style={"marginBottom": "4px"}),
              html.Div(f"Dataset: {dataset_name}"),
              html.Div("Team: " + ", ".join(team)),
              html.A(GITHUB_URL, href=GITHUB_URL, target="_blank")]
    kpis = [kpi_cards(dataset_kpis(df))] if df is not None else []
    app.layout = html.Div(header + kpis + [dcc.Tabs(tabs)],
                          style={"fontFamily": "sans-serif", "maxWidth": "1200px", "margin": "auto", "padding": "16px"})

    if df is not None:
        # callback: when the state changes, run Query 4 again on that state
        @app.callback(Output("q4-content", "children"), Input("q4-state", "value"))
        def update_spatial(state):
            res_df, fig = query_spatial_clustering(df, state=state)
            return [dcc.Graph(figure=fig), data_table(main_table("q4", res_df))]
    return app


# Function: map_to_geo
# Goal: redraw a tile map (scatter_map, whose background is downloaded from a map server) as a plain geo map
#       drawn on US state borders, so that it also works with no internet connection
# Input: fig (plotly Figure)
# Output: plotly Figure (the same one if it has no tile map traces)
def map_to_geo(fig):
    if not any(trace.type == "scattermap" for trace in fig.data):
        return fig
    geo_fig = go.Figure()
    for trace in fig.data:
        geo_fig.add_trace(go.Scattergeo(
            lat=trace.lat, lon=trace.lon, name=trace.name, mode="markers",
            legendgroup=trace.legendgroup, showlegend=trace.showlegend,
            marker=dict(color=trace.marker.color, size=5, opacity=trace.marker.opacity),
            customdata=trace.customdata, hovertemplate=trace.hovertemplate))
    geo_fig.update_layout(title=fig.layout.title, legend=fig.layout.legend, template="plotly_white",
                          margin=dict(l=0, r=0, t=50, b=0), height=600)
    # US map with state borders, zoomed on the points
    # (the US projection shows the whole country: zoom on the state with the mouse wheel)
    geo_fig.update_geos(scope="usa", showsubunits=True,
                        subunitcolor="#9AA3B2", landcolor="#F4F4F0", showland=True)
    return geo_fig


# Function: offline_geo_assets
# Goal: script that gives plotly.js the US state shapes directly, instead of downloading them from cdn.plot.ly
# Input: none (reads assets/usa_110m.json, from the sane-topojson package, MIT license)
# Output: str, a <script> tag to put before plotly.js (empty if the file is missing)
def offline_geo_assets():
    shapes = Path("assets/usa_110m.json")
    if not shapes.exists():
        return ""
    return f"<script>window.PlotlyGeoAssets = {{topojson: {{usa_110m: {shapes.read_text()}}}}};</script>"


# Function: export_dashboard_html
# Goal: write a static HTML copy of the dashboard (evidence that it works, can be opened without Python)
# Input: results (dict), team (list of str), dataset_name (str), path (str or Path), df (pd.DataFrame, optional)
# Output: str, path of the written file
def export_dashboard_html(results, team, dataset_name, path, df=None):
    parts = [offline_geo_assets(), f"<h1>US Accidents (2016-2023): when, where and how</h1>",
             f"<p><b>Dataset:</b> {dataset_name}<br><b>Team:</b> {', '.join(team)}<br>"
             f"<b>GitHub:</b> <a href='{GITHUB_URL}'>{GITHUB_URL}</a></p>"]
    if df is not None:
        parts.append("<ul>" + "".join(f"<li><b>{k}:</b> {v}</li>" for k, v in dataset_kpis(df)) + "</ul>")
    for i, key in enumerate(["q1", "q2", "q3", "q4"]):
        title, text = QUERY_INFO[key]
        res_df, fig = results[key]
        parts.append(f"<h2>{title}</h2><p>{text}</p>")
        # plotly.js is embedded once (first chart) and maps need no download, so the file also works offline
        parts.append(map_to_geo(fig).to_html(full_html=False, include_plotlyjs=(i == 0)))
        parts.append(main_table(key, res_df).to_html(index=False, border=0, classes="tbl"))
    style = ("<style>body{font-family:sans-serif;max-width:1200px;margin:auto;padding:16px}"
             ".tbl{border-collapse:collapse;font-size:13px}.tbl td,.tbl th{padding:4px 8px;border-bottom:1px solid #ddd}</style>")
    html_page = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>US Accidents dashboard</title>{style}</head><body>{''.join(parts)}</body></html>"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html_page, encoding="utf-8")
    return str(path)
