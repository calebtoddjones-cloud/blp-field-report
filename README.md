# BLP Field Report

**A web app that turns structured after-action reports from the field into analytics and ML forecasts of how military platforms perform, including systems that don't exist yet.**

Units file short reports after each task: which platforms they used, the conditions (terrain, weather, electronic warfare), how each platform performed, and what broke. The app stores the reports, makes them explorable for analysts, and trains models that forecast how a new or modified system would perform before anyone builds it.

> All platform data and sample reports in this repo are synthetic or illustrative. No real operational data is included.

**Tech stack:** Python · Streamlit · scikit-learn · Plotly · SQLite · three.js

![Design Lab: start from a known system and see each outcome's trade-off](docs/screenshots/lab_design.png)

---

## What it does

### 1. Field reporting
- A 5-step guided form (Unit & task → Conditions → Platforms & ratings → Malfunctions & result → Review), plus a Quick mode with only the required answers.
- Each platform gets its own rating card: effectiveness plus six traits (maintenance, spare parts, platform survivability, crew survivability, lethality, how hard it is to hit).
- Questions appear only when they apply. For example, "limiting factor" shows up only if the outcome wasn't a success. Answers are color-coded from worst to best, and missing required fields are flagged with one-click fixes.

![Guided 5-step report form](docs/screenshots/report_form.png)

### 2. Report database
- Filterable, color-coded table with a detail panel for each report, CSV export and admin-protected data management.
- Shares its database layout with a companion desktop app, so both read and write the same file. Older databases are upgraded automatically, and a backup is saved first.

![Report database with color-coded outcomes](docs/screenshots/report_database.png)

### 3. Analytics
- **Insights:** an analyst console with tactical tables, officer-level insights, a sector map, a scorecard (adjusted averages, composite score, radar charts, heatmaps), weapon profiles and a 3D model viewer.
- **Graphs:** interactive Plotly views that rebuild from live data:
  - networks of platforms used together and platform-to-malfunction links
  - learning curves showing estimates settling as reports arrive
  - 3D effectiveness landscapes
  - Sankey flows from conditions to outcome to limiting factor
  - animated week-by-week bubble charts

![Insights: effectiveness by platform category and enemy EW level](docs/screenshots/insights.png)

### 4. Lab: forecasting new system designs
Start from the closest existing system and adjust its capability profile: armor, signature, mobility, guidance link, jamming resistance, reach and crew. Separate random-forest models then forecast six outcomes: effectiveness, platform survival, crew survival, ease of maintenance, how hard the system is to hit, and loss risk. Changes show up as **trade-offs** rather than one score.

Tools on the page:
- **Trade-off profile and stat-modifier waterfall:** how far the design moved from the original, and why.
- **Sweet-spot finder:** set mission priorities, then sweep one characteristic or a two-way heatmap to find the best configuration.
- **Trade space:** compare the design with every reported system under the chosen conditions.
- **EW stress test and sensitivity analysis.**
- **Hangar:** save and compare designs within a session.

![Sweet-spot finder and trade space](docs/screenshots/lab_sweet_spot.png)

#### Model trust and validation
The forecasts are only useful if they can be trusted, so the Lab shows its own reliability:
- **Holdout error vs. a baseline** for each outcome, with the train/test split done by report (not by row) to avoid leakage. Seed fixed at 42.
- **Comparison against simpler models:** the random forest vs. a single decision tree and a linear model.
- **Confidence** taken from the spread of predictions across the forest's trees.
- **Extrapolation alerts** when a design sits far from any real system in the data.
- **Planted-pattern check:** the synthetic data generator embeds known effects, and the models are tested on whether they recover them. Examples:
  - armor helps up to medium, then hurts
  - jamming resistance reduces the EW penalty
  - signature drives survival, with diminishing returns
- Requires at least 60 rated platform cards before forecasting.

![Model trust panel: holdout error vs. baseline, model comparison, planted-pattern checks](docs/screenshots/lab_model_trust.png)

---

## Run it locally

```bash
git clone https://github.com/calebtoddjones-cloud/blp-field-report.git
cd blp-field-report
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. A SQLite database (`field_reports.db`) is created on first use. Click **Load sample reports** to fill it with synthetic data. To point the app at an existing database, set the `BLP_DB` environment variable to its path.

### Deploying (Streamlit Community Cloud)
Deploy from this repo with `app.py` as the main file. Optional secrets:

```toml
BLP_ADMIN_CODE = "your-passcode"   # protects delete and load-data actions
BLP_AUTO_SAMPLE = "1"              # refill with 150 synthetic reports when the app starts empty
```

On the free tier the database is not permanent, so export CSVs to keep any submitted reports.

---

## Project structure

| File | Purpose |
|---|---|
| `app.py` | App shell and main pages |
| `data.py` | Platform catalog, answer options, database layer and migrations, synthetic data generator |
| `graphs.py` | Interactive graph views (Plotly) |
| `lab.py` | Design Lab: scikit-learn forecasting models, validation and the three.js hologram |
| `profiles.py` | Estimated capability profile for each catalog platform (illustrative) |
| `analyst_base.html` / `build_analyst.py` | Analyst console with embedded 3D models, and its build script |
| `widgets.py` | Custom UI components: color-coded answer buttons, badges, styling |
| `.streamlit/config.toml` | Theme |

To change a question's options or colors, edit its option list in `data.py`, for example
`EW_LEVELS = [("None", GREEN), ("Low", LIME), ("Medium", ORANGE), ("High", RED)]`.
