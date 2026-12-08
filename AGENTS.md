# AGENTS.md : contexte du projet pour les agents de code (Codex, Claude Code)

Ce fichier est lu par Codex (AGENTS.md) et par Claude Code (via CLAUDE.md qui l'importe).
Une seule source de règles : modifier ce fichier, jamais CLAUDE.md.

## Le projet
Projet final du cours **Programming for Data Science** (ESILV, Hugo Alatrista-Salas).
Équipe : Nazim Bougadoum (chef), Akihito Raffin, Baptiste Marseille.
Dataset : **US Accidents (2016-2023)**, Kaggle `sobhanmoosavi/us-accidents`, fichier échantillonné
`US_Accidents_March23_sampled_500k.csv` (500 000 accidents, 46 colonnes).
Dataset externe (point bonus) : population des États américains (US Census Bureau).

But : appliquer le processus KDD (sélection, nettoyage, transformation, fouille, interprétation)
et présenter 4 analyses dans un dashboard Dash.

## Organisation du code (IMPORTANT)
On ne travaille PAS à trois dans le même `.ipynb` (conflits git impossibles à résoudre).
Chaque partie est un fichier Python au format **jupytext "percent"** dans `parts/` :
- les cellules de code commencent par `# %%`
- les cellules markdown commencent par `# %% [markdown]` et chaque ligne de texte commence par `# `

Le script `build_notebook.py` concatène les parties dans l'ordre et produit
`Bougadoum_notebook.ipynb` (exécuté). Ne jamais éditer ce `.ipynb` à la main.

| Fichier | Responsable | Contenu |
|---|---|---|
| `parts/00_intro.py` | Nazim | équipe, lien GitHub, imports, constantes |
| `parts/01_data.py` | Akihito | chargement, nettoyage, résumé, description du dataset, population |
| `parts/02_grouping.py` | Akihito | Requête 1 : regroupement (accidents par État, pour 100 000 habitants) |
| `parts/03_pattern_mining.py` | Baptiste | Requête 2 : motifs fréquents et règles d'association |
| `parts/04_spatial.py` | Baptiste | Requête 4 : clustering spatial (DBSCAN) |
| `parts/05_forecast.py` | Nazim | Requête 3 : prévision temporelle |
| `parts/06_dashboard.py` | Nazim | dashboard Dash + export HTML |
| `parts/07_main.py` | Nazim | fonction `main()` qui appelle tout et lance le dashboard |

Chacun ne modifie QUE ses fichiers. Les parties s'exécutent les unes après les autres dans le
même notebook : une partie peut utiliser les imports de `00_intro.py` et les fonctions des parties
précédentes, mais ne doit **rien exécuter au niveau global** en dehors des définitions de
fonctions et des cellules markdown. Tout s'exécute depuis `main()`.
Pour tester sa partie seul, ajouter en fin de fichier un bloc protégé :
`if __name__ == "__main__" and RUN_PART_TESTS:` (le build met `RUN_PART_TESTS = False`).

## Contrat entre les parties (à respecter exactement)
```python
load_data(file_path) -> pd.DataFrame                          # CSV brut
clean_data(df) -> pd.DataFrame                                 # colonnes gardées, types, dates
summarize_data(df) -> dict                                     # affiche et renvoie le résumé
load_population(file_path) -> pd.DataFrame                     # colonnes: State (code 2 lettres), Population
query_accidents_by_state(df, pop_df) -> (pd.DataFrame, go.Figure)
query_pattern_mining(df, min_support=..., min_confidence=...) -> (pd.DataFrame, go.Figure)
query_forecast(df, horizon=12) -> (pd.DataFrame, go.Figure)
query_spatial_clustering(df, state="CA", eps_km=..., min_samples=...) -> (pd.DataFrame, go.Figure)
build_dashboard(results, team, dataset_name, df=None) -> dash.Dash
export_dashboard_html(results, team, dataset_name, path, df=None) -> str
```
`results` est un dict : `{"q1": (df, fig), "q2": (df, fig), "q3": (df, fig), "q4": (df, fig)}`.
Le dashboard rappelle `query_spatial_clustering(df, state=...)` quand on change d'État : elle doit
rester rapide (moins de 30 s). Toutes les figures sont des figures **Plotly** (`plotly.graph_objects.Figure`), pour être
réutilisées telles quelles dans le dashboard Dash.

Colonnes produites par `clean_data` (les autres parties s'appuient dessus) :
`ID, Severity, Start_Time (datetime), Start_Lat, Start_Lng, City, County, State, Weather_Condition,
Temperature(F), Visibility(mi), Precipitation(in), Wind_Speed(mph), Sunrise_Sunset,
Amenity, Bump, Crossing, Give_Way, Junction, No_Exit, Railway, Roundabout, Station, Stop,
Traffic_Calming, Traffic_Signal, Turning_Loop` + colonnes dérivées `Year, Month, Hour, Weekday`.

## Règles de notation à respecter (sinon pénalités)
1. **Chaque fonction** a ce bloc de commentaire juste au-dessus, sinon -2 points :
   ```python
   # Function: nom_de_la_fonction
   # Goal: ce que fait la fonction
   # Input: paramètres et leur type
   # Output: ce qui est renvoyé
   def nom_de_la_fonction(...):
   ```
   et des commentaires sur les lignes importantes.
2. **Chaque indicateur** est expliqué dans une cellule markdown, en mots simples : ce qu'il
   représente, comment il est calculé, comment le lire. Sinon -2 points par indicateur.
3. Toute colonne supprimée ou tout filtre appliqué est justifié (commentaire ou markdown).
4. Avant chaque requête : une cellule markdown qui décrit la question posée ; après : une cellule
   markdown d'interprétation des résultats.
5. Code et markdown du notebook en **anglais** (cours en anglais).

## Données
- `data/raw/US_Accidents_March23_sampled_500k.zip` : échantillon officiel de 500 000 lignes, versionné
  (52 Mo). `pd.read_csv` lit le zip directement, ne pas le décompresser. Rien à télécharger.
- `data/external/` : population des États (petit fichier, versionné).

## Git
- Commits petits et fréquents, un par étape, message clair en anglais.
- **Aucune** mention d'un outil d'IA (Claude, Codex...) dans les commits, PR ou fichiers : pas de
  ligne `Co-Authored-By`, pas de "Generated with...". Seuls les membres de l'équipe apparaissent
  comme auteurs.
- Ne pas committer d'autre fichier de plus de 50 Mo (ni le CSV décompressé).

## Vérifier sa partie
Le notebook final et le dashboard HTML sont construits et poussés **uniquement par Nazim**
(machine de référence). Les autres membres testent avec `--test` et ne committent pas
`Bougadoum_notebook.ipynb` ni `deliverables/` : les calculs d'optimisation (Holt-Winters, SARIMA)
peuvent varier au dernier chiffre d'une machine à l'autre.
Les dépendances sont installées par le membre lui-même avant de lancer l'agent (le bac à sable
de Codex bloque souvent le réseau). Si un paquet manque, l'agent s'arrête et le signale.
```bash
pip install -r requirements.txt
python build_notebook.py            # assemble et exécute le notebook complet
python build_notebook.py --no-exec  # assemble seulement
```
