# Decant

*Taste, with confidence.*

A household wine app. Photograph a bottle or type its name, and Decant predicts how much you'll like it from the wines you've already rated. Built for two people sharing one cellar, not as multi-tenant SaaS.

## What it does

- Add wines: upload a label photo (OpenAI Vision extracts producer, region, vintage and tasting features) or type the name (the model infers a feature profile from what it knows about the wine).
- Predict palate match: a centred-cosine score against the average flavour profile of the wines you liked. The maths is in [docs/ALGORITHM.md](docs/ALGORITHM.md).
- Browse the collection: search and filter, with a "you've had this" badge when a new wine matches one already in the cellar.
- See your palate at a glance: a stats tab with top regions, top wines and your ideal flavour profile per wine colour.

## Architecture

- Streamlit for the UI.
- Supabase (PostgreSQL and Auth) for the wine table and household login.
- OpenAI for photo extraction and text inference (Vision and chat completions).
- No background workers, scheduled tasks or caching beyond Streamlit's built-ins: one Python process per user session.

The household shares one Supabase account. Anonymous visitors can browse the gallery and palate maps but can't add wines or call the OpenAI API.

## Setup

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv run --with-requirements requirements.txt streamlit run app.py
```

The app opens at `http://localhost:8501`. Without secrets, it runs in read-only preview mode on the bundled `data/history.csv` sample.

To connect the live cellar, add `.streamlit/secrets.toml`:

```toml
OPENAI_API_KEY = "sk-..."
SUPABASE_URL = "https://YOURPROJECT.supabase.co"
SUPABASE_KEY = "eyJ..."         # the anon key, not service_role
CELLAR_ID = "..."               # UUID of the row in the cellars table
CONTACT_EMAIL = "you@example.com"  # optional; used for the 'need help?' mailto
```

The Supabase URL and anon key are in your project's API settings. `CELLAR_ID` is the UUID of your household's cellar row.

## Tests

```bash
uv run pytest --no-cov -q
```

The suite covers the palate engine, the data access layer, schema validation, Supabase session helpers, a styling regression (no inline CSS in `app.py`) and wine matching for spotting wines you've had before.

## Repository layout

```text
app.py                          Streamlit entry point. Routes to tab modules.
src/decant/
    palate_engine.py            Centred-cosine scoring + verdict assignment.
    schema.py                   Pydantic models for the wine schema.
    supabase_session.py         Auth and client-getter helpers.
    wines_repo.py               CRUD against the wines table.
    services/
        data_access.py          Normalise wine DataFrames; single source of schema truth.
        image_storage.py        Local bottle-photo storage.
        vision_extract.py       OpenAI Vision call for label extraction.
        wine_match.py           Token-based "have I had this before" matching.
    ui/
        auth_form.py            Sign-in popover and help-by-email fallback.
        components.py           Plotly chart functions (radars, decision boundary).
        helpers.py              Small UI helpers (vintage display, empty-state diagnostics).
        styles.py               Inline CSS, both global and gallery-scoped.
        tab_add_wine.py         Tab 1 body.
        tab_palate_maps.py      Tab 2 body.
        tab_stats.py            Tab 3 body.
        tab_gallery.py          Tab 4 body.
tests/                          pytest suite.
docs/                           Algorithm, security, design system.
sql/                            Migrations and RLS policies.
```

## Status

A personal project for household use. Not looking for outside contributions or feature requests.

## License

MIT, see [LICENSE](LICENSE).
