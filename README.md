# Content-Based Movie Recommendation System

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-6.1-092E20?style=flat-square&logo=django&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-1F6FEB?style=flat-square)

A production-structured, stateless content-based movie recommendation web application built with Django, scikit-learn, NLTK, NumPy, and PyArrow. It decouples offline model training from online request serving through compact, memory-mapped nearest-neighbour artifacts and exposes both a server-rendered web interface and JSON API endpoints.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Project Directory Structure](#project-directory-structure)
- [Installation and Setup](#installation-and-setup)
- [Environment Configuration](#environment-configuration)
- [Running the Application](#running-the-application)
- [Application Workflow](#application-workflow)
- [API Documentation](#api-documentation)
- [Data Storage and Artifact Design](#data-storage-and-artifact-design)
- [Screenshots and Visual Assets](#screenshots-and-visual-assets)
- [Usage Instructions](#usage-instructions)
- [Evaluation Metrics](#evaluation-metrics)
- [Testing and Code Quality](#testing-and-code-quality)
- [Deployment](#deployment)
- [Security Considerations](#security-considerations)
- [Future Enhancements](#future-enhancements)
- [Contribution Guidelines](#contribution-guidelines)
- [License](#license)
- [Author](#author)

---

## Project Overview

Content-based recommendation solves the item cold-start problem by comparing descriptive metadata rather than relying on user interaction histories. This project transforms structured film metadata (genres, keywords, studios, countries, directors, cast, plot overview, and tagline) into unit-normalised latent vectors and precomputes exact top-50 cosine-similarity neighbours for each film.

At runtime, the Django application operates without a relational database (`DATABASES = {}`). It loads the precomputed artifacts once per serving process on a background thread using read-only memory mapping (`mmap_mode="r"`), enabling fast startup, bounded RAM usage, and immediate search responsiveness on a fresh clone.

The repository ships with a prebuilt `demo_model/` trained on a combined 600-movie sample catalog (`combined_tmdb_600`) spanning Hollywood, animation, international cinema, and 192 South Indian films (Tamil, Telugu, Malayalam, and Kannada). The offline pipeline is built to ingest full TMDB-shaped CSV exports for larger production catalogs.

---

## Key Features

### Implemented
- **Five-Stage Offline Training Pipeline (`training/train.py`)**: Load with malformed-row skipping and centralised column aliasing, quality filtering (`status == "Released"`, non-null date, minimum-vote tier presets or `--include-unvoted`, case-insensitive title deduplication), stemmed text feature construction (2x genre weighting, entity normalisation, `Sci-Fi` canonicalisation, cached NLTK `SnowballStemmer`), vectorisation (`TfidfVectorizer` with `(1, 2)` n-grams and `sublinear_tf=True` followed by `TruncatedSVD` up to 500 components and L2 `Normalizer`), and chunked cosine top-50 neighbour extraction (1,024-row blocks using `np.argpartition`).
- **Low-Memory Serving Engine (`recommender/engine.py`)**: Thread-safe `MovieRecommender` singleton loaded once per process in a daemon thread launched from `AppConfig.ready()` (guarded against Django's development autoreloader, management commands, and `pytest`). Neighbour matrices are opened with `np.load(..., mmap_mode="r")` and validated against `config.json`.
- **Precision-Focused Title Matching (`recommender/matching.py`)**:
  - Live autocomplete (`/api/search/`) returns only `exact`, `prefix` (`bisect` over sorted lowercase keys), and `substring` matches to prevent unrelated suggestions while typing.
  - Query submission (`resolve`) applies `exact` -> `prefix` -> `substring` -> `fuzzy` (`difflib.get_close_matches`, cutoff `0.6`, rejecting weak false positives unless similarity is at least `0.75` or shares the first two characters).
- **Dual HTML and JSON Interface (`recommender/views.py`)**: Serves HTML by default and JSON when `?format=json` or `Accept: application/json` is supplied. Returns structured error payloads (HTTP `400`, `404`, `500`, `503`) without exposing tracebacks.
- **External Link Generation (`recommender/links.py`)**: Builds TMDB `w500` poster URLs (falling back to a local SVG placeholder when missing), Google search links, and direct IMDb title links (or IMDb search URLs when `imdb_id` is absent).
- **Glassmorphism Web Interface**: Dark steel-blue frosted-glass UI built with Django templates, vanilla JavaScript, and custom CSS featuring a pill-shaped debounced (250 ms) ARIA combobox with keyboard navigation (`ArrowUp`, `ArrowDown`, `Enter`, `Escape`), automatic dismissal of stale not-found alerts when editing or clearing the query, cold-start loading progress bar, responsive 5/3/2-column card grid, similarity percentage bars, and three cinema collection cards (`South Indian Cinema`, `Sci-Fi & Thrillers`, `Animation & Classics`).
- **Offline Evaluation Script (`training/evaluate.py`)**: Reports genre-overlap Precision@K (`K=5, 10, 15`), mean Jaccard genre similarity@15, intra-list diversity@15, catalog coverage@15, and qualitative top-5 sanity checks in `demo_model/eval.json`.
- **Deployment Configurations**: Preconfigured for Gunicorn (`1 worker, 4 threads`), WhiteNoise compressed manifest static file serving, Docker (multi-stage non-root build), Render (`render.yaml`), and Heroku (`Procfile`, `runtime.txt`).

---

## System Architecture

The system enforces strict separation between offline artifact generation and online request serving. Retraining-only scikit-learn pickle files (`tfidf_vectorizer.pkl`, `svd_model.pkl`) are excluded from version control and are never imported or deserialised at serving time.

```mermaid
flowchart LR
    subgraph Offline["Offline Training Pipeline (training/train.py)"]
        CSV["TMDB-Shaped CSV"] --> S1["1. Load & Alias Columns"]
        S1 --> S2["2. Filter (Released, Votes, Dedup)"]
        S2 --> S3["3. Features (2x Genres, Stemming)"]
        S3 --> S4["4. TF-IDF (1,2) -> SVD (500) -> L2 Norm"]
        S4 --> S5["5. Chunked Cosine Top-50 (1,024 rows)"]
    end

    subgraph Artifacts["Model Directory (demo_model / MODEL_DIR)"]
        PQ["movie_metadata.parquet (snappy)"]
        IDX["neighbors_idx.npy (int32)"]
        SCR["neighbors_scores.npy (float32)"]
        MAP["title_to_idx.json"]
        CFG["config.json"]
        EVAL["eval.json"]
    end

    subgraph Online["Online Serving (Django + Gunicorn 1w/4t)"]
        INIT["AppConfig.ready() Daemon Thread"] --> ENG["MovieRecommender (mmap_mode='r')"]
        ENG --> MATCH["TitleMatcher (bisect + substring + fuzzy)"]
        ENG --> LINKS["URL Builders (TMDB, Google, IMDb)"]
        MATCH --> VIEWS["Views: /, /api/search/, /api/model-status/, /api/health/"]
        LINKS --> VIEWS
        VIEWS --> WN["WhiteNoise Static Assets + Glassmorphism UI"]
    end

    S2 --> PQ
    S2 --> MAP
    S4 --> CFG
    S5 --> IDX
    S5 --> SCR
    Artifacts --> INIT
```

### Mathematical Formulation

1. **Feature Document**: Concatenates genres twice (higher weight), keywords, normalised studio tokens, normalised country tokens, normalised director tokens, normalised cast tokens, plot overview, and tagline (for example, `Warner Bros.` becomes `warnerbros`, `Christopher Nolan` becomes `christophernolan`, and `Sci-Fi` is canonicalised to `science fiction`). Tokens are lowercased, stripped of punctuation, and stemmed with NLTK `SnowballStemmer("english")` (cached with `functools.lru_cache(maxsize=65536)`).
2. **TF-IDF Vectorisation**: Uses `TfidfVectorizer(ngram_range=(1, 2), max_features=15000, stop_words="english", sublinear_tf=True, min_df=2, dtype=np.float32)`:
   $$\text{tfidf}(t, d) = \bigl(1 + \log \text{tf}(t, d)\bigr) \cdot \log \frac{1 + N}{1 + \text{df}(t)}$$
3. **Dimensionality Reduction and Normalisation**: Applies `TruncatedSVD(n_components=min(500, n_features - 1, n_samples - 1), random_state=42)` followed by L2 `Normalizer(copy=False)`. For unit-length vectors, cosine similarity reduces to a matrix dot product:
   $$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = \mathbf{u} \cdot \mathbf{v}$$
4. **Chunked Top-K Selection**: Multiplies blocks of 1,024 query rows against the transposed reduced matrix, masks self-similarity with `-np.inf`, selects top-K indices in linear time with `np.argpartition`, sorts only the retained K candidates descending, clamps scores to `[-1.0, 1.0]`, and writes `int32` indices and `float32` scores.

---

## Technology Stack

| Category | Technology | Version (Pinned) | Purpose |
| --- | --- | --- | --- |
| Web Framework | Django | `6.1.4` | Routing, views, templates, CSRF, error handling |
| WSGI Server | Gunicorn | `27.0.1` | Production serving (`1 worker, 4 threads`) |
| Static Assets | WhiteNoise | `6.12.0` | Compressed manifest static file serving |
| ML / NLP | scikit-learn | `1.10.0` | `TfidfVectorizer`, `TruncatedSVD`, `Normalizer` |
| Stemming | NLTK | `3.10.4` | `SnowballStemmer` (English, no corpus download required) |
| Numerical Arrays | NumPy | `2.5.5` | Chunked similarity math and read-only `memmap` arrays |
| Tabular Data | pandas | `3.1.2` | CSV ingestion, filtering, metadata preparation |
| Columnar Storage | PyArrow | `26.0.1` | Snappy-compressed Parquet serialisation |
| Env Config | python-dotenv | `1.2.4` | Local `.env` loading |
| Testing | pytest, pytest-django | `9.2.0`, `4.14.0` | Unit and integration test suite |
| Linting | ruff | `0.17.8` | Static code analysis and style checks |
| Frontend | Django Templates, Vanilla JS, CSS | — | Glassmorphism UI, accessible autocomplete, responsive grid |

---

## Project Directory Structure

```text
movie-recommendation-system/
├── manage.py                       # Django CLI entry point
├── requirements.txt                # Pinned Python dependencies
├── pyproject.toml                  # Project metadata, pytest, and ruff configuration
├── Dockerfile                      # Multi-stage slim runtime image (non-root user)
├── Procfile                        # Heroku/Render Gunicorn start command
├── render.yaml                     # Render blueprint specification
├── runtime.txt                     # Target Python runtime for PaaS deployment
├── .env.example                    # Environment variable template
├── .dockerignore                   # Docker build context exclusions
├── .gitignore                      # Excludes .env, .venv, staticfiles, *.pkl, data/raw/*
├── LICENSE                         # MIT License
├── README.md                       # Project documentation
├── config/
│   ├── __init__.py
│   ├── settings.py                 # Environment-driven Django settings & logging
│   ├── urls.py                     # Root URL routing & 404/500 handlers
│   └── wsgi.py                     # Gunicorn WSGI application
├── recommender/
│   ├── __init__.py
│   ├── apps.py                     # Background model loader launch with safety guards
│   ├── engine.py                   # MovieRecommender, ModelStatus, singleton accessors
│   ├── exceptions.py               # Typed recommender exception hierarchy
│   ├── links.py                    # TMDB poster, Google, and IMDb URL builders
│   ├── matching.py                 # Exact/prefix/substring autocomplete & guarded fuzzy match
│   ├── urls.py                     # Application routes
│   ├── views.py                    # HTML/JSON views & health/status/search endpoints
│   ├── templates/recommender/
│   │   ├── base.html               # Base layout with cinematic background layer
│   │   ├── index.html              # Home hero, search bar, loading bar, collection cards
│   │   └── partials/
│   │       ├── _results.html       # Results banner, metadata, did-you-mean, grid
│   │       └── _movie_card.html    # Individual movie card partial
│   └── static/recommender/
│       ├── css/styles.css          # Glassmorphism design system & responsive breakpoints
│       ├── js/app.js               # Status polling, autocomplete, keyboard nav, alert reset
│       └── img/
│           ├── cinema-bg.jpg       # Background visual asset
│           └── placeholder-poster.svg  # Fallback SVG poster
├── training/
│   ├── __init__.py
│   ├── columns.py                  # Centralised CSV column alias map & defaults
│   ├── features.py                 # List parsing, entity normalisation, stemming
│   ├── neighbours.py               # Chunked cosine top-k computation
│   ├── train.py                    # 5-stage offline training CLI
│   ├── evaluate.py                 # Offline evaluation & qualitative sanity checks
│   ├── generate_sample.py          # Generates synthetic TMDB-shaped base CSV (332 rows)
│   ├── generate_south_extra.py     # Generates 145 additional South Indian film records
│   └── merge_user_movies.py        # Merges supplemental CSVs into combined_movies.csv
├── demo_model/                     # Prebuilt serving artifacts (328 KB committed)
│   ├── config.json
│   ├── eval.json
│   ├── movie_metadata.parquet
│   ├── neighbors_idx.npy
│   ├── neighbors_scores.npy
│   └── title_to_idx.json
├── data/
│   ├── raw/                        # Place external TMDB CSVs here (git-ignored)
│   └── sample/
│       ├── tmdb_sample.csv         # 332 rows (base sample + 4 filter edge-case rows)
│       ├── user_movies_111.csv     # 111 curated international & Indian films
│       ├── south_indian_movies.csv # 42 curated South Indian films
│       ├── south_indian_movies_extra.csv  # 145 curated South Indian films
│       └── combined_movies.csv     # 604 merged raw rows (600 after filtering)
├── docs/
│   └── screenshots/
│       ├── home.jpg                # Home page and search interface screenshot
│       └── results.jpg             # Recommendation results grid screenshot
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_features.py
    ├── test_filter.py
    ├── test_model_loading.py
    ├── test_neighbours.py
    ├── test_recommender.py
    └── test_views.py
```

---

## Installation and Setup

### Prerequisites
- Python `3.11+` (local environment pinned against Python `3.14` binary wheels; adjust versions or `runtime.txt` if deploying on Python `3.12`)
- `git`

### Local Setup

```bash
git clone https://github.com/sriramprasath1209/movie-recommendation-system.git
cd movie-recommendation-system
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python manage.py collectstatic --noinput
```

No database migration step is required because the application is stateless (`DATABASES = {}`).

---

## Environment Configuration

All runtime settings are loaded from environment variables (or a local `.env` file via `python-dotenv`). Copy `.env.example` to `.env` when configuring custom values:

```bash
cp .env.example .env
```

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `SECRET_KEY` | Yes when `DEBUG=False` | Ephemeral per-process key in `DEBUG=True` | Django cryptographic signing key; raises `ImproperlyConfigured` if unset in production. |
| `DEBUG` | No | `True` | Enables debug mode locally. Must be `False` in production. |
| `ALLOWED_HOSTS` | No | `localhost,127.0.0.1,testserver` | Comma-separated permitted hostnames. |
| `MODEL_DIR` | No | `demo_model` | Path to the directory containing model artifacts (relative to project root or absolute). |
| `CSRF_TRUSTED_ORIGINS` | No | Empty | Comma-separated trusted origins for HTTPS form submissions in production. |
| `LOG_LEVEL` | No | `INFO` | Logging verbosity for root and `recommender` loggers. |
| `DJANGO_LOG_LEVEL` | No | `INFO` | Logging verbosity for Django framework loggers. |
| `DISABLE_AUTO_MODEL_LOAD` | No | Unset | Set to `1` / `true` to skip automatic background loading on startup. |

Generate a production `SECRET_KEY`:

```bash
python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
```

---

## Running the Application

### Development Server

```bash
python manage.py runserver
```

Open `http://127.0.0.1:8000/`. To run on an alternate port (for example, alongside another local service on port `8000`):

```bash
python manage.py runserver 8001
```

### Production WSGI Server (Gunicorn)

Use a single worker with multiple threads so the memory-mapped model singleton is shared cleanly across concurrent requests:

```bash
DEBUG=False \
SECRET_KEY="replace-with-generated-key" \
ALLOWED_HOSTS="127.0.0.1,localhost" \
gunicorn config.wsgi --workers 1 --threads 4 --bind 127.0.0.1:8000
```

---

## Application Workflow

```mermaid
sequenceDiagram
    participant U as Browser / Client
    participant D as Django View
    participant M as MovieRecommender
    participant T as TitleMatcher

    Note over D,M: On startup, AppConfig.ready() loads artifacts in a daemon thread
    U->>D: GET /api/model-status/ (polling while loading)
    D->>M: get_status()
    M-->>D: {status: "loading"|"ready"|"error", progress, movies, message}
    D-->>U: 200 OK JSON

    U->>D: GET /api/search/?q=spirit (250 ms debounce)
    D->>M: search_titles("spirit", limit=8)
    M->>T: search("spirit") [exact -> prefix -> substring]
    T-->>M: Ordered matches
    M-->>D: Suggestions JSON (or 503 if loading)
    D-->>U: 200 OK JSON

    U->>D: POST / (title="Spirited Away") or GET /?q=Spirited+Away&format=json
    D->>M: recommend("Spirited Away", n=15)
    M->>T: resolve("Spirited Away") [exact -> prefix -> substring -> guarded fuzzy]
    T-->>M: MatchResult(idx, matched_title, match_type, alternatives)
    M->>M: Slice mmap neighbors_idx[idx, :15] & neighbors_scores[idx, :15]
    M-->>D: Query movie + 15 ranked recommendations with external URLs
    D-->>U: 200 OK HTML or JSON (400 / 404 / 503 on error)
```

---

## API Documentation

| Method | Endpoint | Purpose | Success | Error Statuses |
| --- | --- | --- | --- | --- |
| `GET` | `/api/health/` | Lightweight container/PaaS health probe | `200` | — |
| `GET` | `/api/model-status/` | Background model loading state and progress | `200` | — |
| `GET` | `/api/search/?q=<query>` | Live autocomplete suggestions (up to 8) | `200` | `500`, `503` |
| `GET` / `POST` | `/` | Home UI, recommendation HTML, or JSON (`?format=json` or `Accept: application/json`) | `200` | `400`, `404`, `500`, `503` |

### `GET /api/health/`
```json
{
  "status": "ok",
  "model_status": "ready",
  "movies": 600
}
```

### `GET /api/model-status/`
```json
{
  "status": "ready",
  "progress": 100,
  "movies": 600,
  "message": "Ready (600 movies loaded in 35 ms)."
}
```

### `GET /api/search/?q=spirit`
Returns exact, prefix, and substring matches only (returns an empty `results` array when no matching title exists; returns HTTP `503` with `"error": "model_loading"` during cold start).
```json
{
  "query": "spirit",
  "count": 1,
  "results": [
    {
      "title": "Spirited Away",
      "year": 2001,
      "rating": 8.5,
      "match_type": "prefix"
    }
  ]
}
```

### `GET /?q=Spirited+Away&format=json`
Returns matched movie metadata and 15 ranked neighbours. Additional entries in `recommendations` follow the identical object schema (`rank` `1` through `15`).
```json
{
  "query": "Spirited Away",
  "matched_title": "Spirited Away",
  "match_type": "exact",
  "did_you_mean": [],
  "query_movie": {
    "title": "Spirited Away",
    "year": 2001,
    "rating": 8.5,
    "vote_count": 16200,
    "genres": ["Animation", "Family", "Fantasy"],
    "genres_display": "Animation, Family, Fantasy",
    "studios": ["Studio Ghibli"],
    "studios_display": "Studio Ghibli",
    "directors": ["Hayao Miyazaki"],
    "director_display": "Hayao Miyazaki",
    "cast": ["Rumi Hiiragi", "Miyu Irino", "Mari Natsuki"],
    "cast_display": "Rumi Hiiragi, Miyu Irino, Mari Natsuki",
    "overview": "A young girl wanders into a world ruled by gods, witches, and spirits where humans are changed into beasts and must work in a bathhouse to save her parents.",
    "poster_url": "/static/recommender/img/placeholder-poster.svg",
    "google_url": "https://www.google.com/search?q=Spirited+Away+2001+movie",
    "imdb_url": "https://www.imdb.com/title/tt0245429/",
    "has_poster": false,
    "has_imdb_id": true
  },
  "count": 15,
  "recommendations": [
    {
      "title": "My Neighbor Totoro",
      "year": 1988,
      "rating": 8.1,
      "vote_count": 7800,
      "genres": ["Animation", "Family", "Fantasy"],
      "genres_display": "Animation, Family, Fantasy",
      "studios": ["Studio Ghibli"],
      "studios_display": "Studio Ghibli",
      "directors": ["Hayao Miyazaki"],
      "director_display": "Hayao Miyazaki",
      "cast": ["Noriko Hidaka", "Chika Sakamoto", "Shigesato Itoi"],
      "cast_display": "Noriko Hidaka, Chika Sakamoto, Shigesato Itoi",
      "overview": "Two sisters move to the country with their father to be closer to their hospitalized mother and discover the surrounding forest is inhabited by friendly spirits.",
      "poster_url": "/static/recommender/img/placeholder-poster.svg",
      "google_url": "https://www.google.com/search?q=My+Neighbor+Totoro+1988+movie",
      "imdb_url": "https://www.imdb.com/title/tt0096283/",
      "has_poster": false,
      "has_imdb_id": true,
      "rank": 1,
      "similarity_raw": 0.4668,
      "similarity": 46.7,
      "similarity_int": 47
    }
  ]
}
```

### Error Response Format
| HTTP Status | `error` Code | Condition |
| --- | --- | --- |
| `400` | `invalid_query` | Query is shorter than 2 characters |
| `404` | `movie_not_found` | No movie matched the query (includes `suggestions` array when relevant) |
| `404` | `not_found` | Unknown API route |
| `500` | `internal_error` | Unexpected server exception (details logged server-side) |
| `503` | `model_loading` | Background artifact loading is still in progress |
| `503` | `model_error` | `MODEL_DIR` is missing, incomplete, or failed validation |

---

## Data Storage and Artifact Design

This application intentionally omits a traditional relational database in favour of immutable, precomputed files stored inside `MODEL_DIR` (default `demo_model/`).

### Serving Artifacts (`demo_model/`, 328 KB total)

| File | Disk Size | Format / Dtype | Description |
| --- | --- | --- | --- |
| `movie_metadata.parquet` | `64 KB` | Parquet (snappy) | Movie metadata table (600 rows) |
| `neighbors_idx.npy` | `120 KB` | NumPy `int32` `(600, 50)` | Precomputed top-50 neighbour row indices (mmap read-only) |
| `neighbors_scores.npy` | `120 KB` | NumPy `float32` `(600, 50)` | Cosine similarity scores sorted descending (mmap read-only) |
| `title_to_idx.json` | `16 KB` | JSON object | Lowercase title to row index map |
| `config.json` | `4 KB` | JSON object | Artifact dimensions, hyperparameters, dataset label, build timestamp |
| `eval.json` | `4 KB` | JSON object | Offline evaluation metrics and qualitative sanity checks |

### `movie_metadata.parquet` Schema

| Column | Dtype | Notes |
| --- | --- | --- |
| `title` | `str` | Display title |
| `year` | `int32` | Release year |
| `genres` | `str` | Comma-separated genre names |
| `studios` | `str` | Comma-separated studio names (empty when unavailable) |
| `director` | `str` | Comma-separated director names (populated for 298 records) |
| `cast` | `str` | Comma-separated lead cast names (populated for 298 records) |
| `rating` | `float32` | Average rating (`0.0` for unrated records) |
| `vote_count` | `int32` | Vote count (`0` for unrated records) |
| `poster_path` | `str` | TMDB relative poster path (empty in sample catalog) |
| `imdb_id` | `str` | IMDb identifier (`tt...`; populated for 40 records) |
| `overview` | `str` | Plot synopsis |

### Retraining-Only Artifacts (Git-Ignored)
`tfidf_vectorizer.pkl` and `svd_model.pkl` are written by `training/train.py` for offline reproducibility, ignored by `.gitignore`, and never loaded by Django.

### Sample Catalog Composition (`data/sample/combined_movies.csv`)
- `tmdb_sample.csv` (332 rows): synthetic base dataset with 4 intentionally invalid rows to validate filtering rules.
- `user_movies_111.csv` (111 rows): curated international and Indian titles (26 overlap/enriched with director, cast, and keywords; 85 added).
- `south_indian_movies.csv` (42 rows) and `south_indian_movies_extra.csv` (145 rows): curated Tamil, Telugu, Malayalam, and Kannada titles.
- After filtering and case-insensitive deduplication: **600 unique movies** (328 with ratings, 272 honestly stored as unrated `0.0` / `0` without fabricated scores).

**Dataset Attribution**: This product uses the TMDB API format/metadata conventions but is not endorsed or certified by TMDB. To train on a real full TMDB Movies CSV (obtainable from Kaggle after login), place it in `data/raw/` and run the retraining workflow below.

---

## Screenshots and Visual Assets

### Home Page and Search Interface
![Home page showing the glassmorphism search bar and three cinema collection cards](docs/screenshots/home.jpg)

### Recommendation Results View
![Recommendation results for Interstellar displaying match scores, metadata, and responsive 5-column card grid](docs/screenshots/results.jpg)

Supporting static visual assets included in the repository:
- `recommender/static/recommender/img/cinema-bg.jpg`: steel-blue glassmorphism backdrop image
- `recommender/static/recommender/img/placeholder-poster.svg`: fallback poster rendered whenever `poster_path` is empty or fails to load

---

## Usage Instructions

### Searching Movies in the Web UI
1. Open `http://127.0.0.1:8000/`.
2. Wait briefly if the model-loading progress bar is visible (local startup typically completes in under 50 ms on the 600-movie index).
3. Begin typing a title (for example, `Spirited Away`, `Inception`, `Vikram`, `RRR`, `Drishyam`, `K.G.F: Chapter 1`, `Ponniyin Selvan: I`, or `Maanadu`).
4. Navigate autocomplete suggestions with `ArrowUp` / `ArrowDown` and press `Enter`, or submit directly with the arrow button.
5. Minor typos with matching opening prefixes or high similarity (such as `incepshun` -> `Inception` or `vikrm` -> `Vikram`) are resolved automatically with a "Did you mean" bar. Missing titles display a warning alert that automatically clears when the search box is edited or emptied.
6. Each result card displays rank, match percentage, genres, overview snippet, similarity bar, rating/vote count (or director when unrated), and `Google` / `IMDb` links.

### Retraining on a Custom TMDB-Shaped CSV

```bash
python training/train.py \
  --csv data/raw/tmdb_movies.csv \
  --min-votes high \
  --max-features 15000 \
  --svd-components 500 \
  --top-k 50 \
  --chunk-size 1024 \
  --dataset-label tmdb_full \
  --output models/custom
```

CLI options:
- `--min-votes`: `low` (`5`), `medium` (`50`), or `high` (`500`, default).
- `--include-unvoted`: retain rows with `vote_count == 0` when ingesting curated lists lacking vote counts.
- `--output`: target artifact directory (default `demo_model`).

Evaluate and serve the custom model:

```bash
python training/evaluate.py --model-dir models/custom --sample-size 300
MODEL_DIR=models/custom python manage.py runserver
```

To regenerate the merged 600-movie sample catalog from scratch:

```bash
python training/generate_sample.py
python training/generate_south_extra.py
python training/merge_user_movies.py
python training/train.py \
  --csv data/sample/combined_movies.csv \
  --min-votes high \
  --include-unvoted \
  --output demo_model \
  --dataset-label combined_tmdb_600
```

---

## Evaluation Metrics

Computed by `training/evaluate.py` and recorded in `demo_model/eval.json` (`dataset_label = "combined_tmdb_600"`, `movie_count = 600`, random sample `n = 300`, `seed = 42`):

| Metric | Value |
| --- | --- |
| Genre-overlap Precision@5 | `0.9980` |
| Genre-overlap Precision@10 | `0.9953` |
| Genre-overlap Precision@15 | `0.9893` |
| Mean Jaccard Genre Similarity@15 | `0.6892` |
| Intra-list Diversity@15 | `0.4163` |
| Catalog Coverage@15 | `0.9967` |

Qualitative top-5 sanity checks from `demo_model/eval.json`:

| Query | Top 5 Neighbours (Cosine Score) |
| --- | --- |
| `Spirited Away` | `My Neighbor Totoro` (`0.4668`), `Kiki's Delivery Service` (`0.4508`), `Ponyo` (`0.4084`), `The Secret World of Arrietty` (`0.3764`), `Skyward Apprentice` (`0.3733`) |
| `Inception` | `Interstellar` (`0.2737`), `Terminator 2: Judgment Day` (`0.2425`), `Lucia` (`0.2334`), `Tenet` (`0.2317`), `The Matrix` (`0.2273`) |
| `The Dark Knight` | `The Prestige` (`0.2657`), `Oppenheimer` (`0.2249`), `Thuppakki` (`0.2235`), `Billa` (`0.2149`), `Inception` (`0.2108`) |
| `The Godfather` | `GoodFellas` (`0.3479`), `Underworld Ledger` (`0.2043`), `Joji` (`0.1986`), `Léon: The Professional` (`0.1958`), `False Testimony` (`0.1925`) |

> Metrics above reflect the 600-movie combined sample catalog (`combined_tmdb_600`), where curated entries and genre archetypes are well separated. Metrics will differ on full, noisier TMDB exports.

---

## Testing and Code Quality

Run the automated test suite and linter:

```bash
pytest -v
ruff check .
```

Test coverage across `tests/` (20 tests):
- `test_features.py` (4 tests): JSON/Python-literal/pipe/CSV/null list parsing, multi-word entity normalisation, Snowball stemming, and 2x genre weighting with director/cast tokens.
- `test_filter.py` (2 tests): released-only filtering, min-vote tier presets, case-insensitive deduplication keeping highest votes, and malformed CSV row skipping.
- `test_model_loading.py` (4 tests): clear `ModelLoadError` diagnostics for missing `MODEL_DIR`, incomplete artifact directories, corrupt `config.json`, and shape mismatches.
- `test_neighbours.py` (1 test): equivalence of chunked top-K against brute-force cosine similarity, self-exclusion, descending sort order, `[-1, 1]` bounds, and `int32`/`float32` dtypes.
- `test_recommender.py` (6 tests): exact/prefix/substring/fuzzy ordering, case-insensitivity, 15-item responses, false-positive fuzzy rejection (`patasu`), read-only `memmap` flags, and URL builders.
- `test_views.py` (3 tests): HTML and JSON responses on `/`, `/api/search/`, `/api/model-status/`, `/api/health/`, HTTP `503` while loading, HTTP `400` on too-short queries, and HTTP `404` on unknown titles.

---

## Deployment

### Render
`render.yaml` defines a complete blueprint:
- **Build Command**: `pip install -r requirements.txt && python manage.py collectstatic --noinput`
- **Start Command**: `gunicorn config.wsgi --workers 1 --threads 4 --bind 0.0.0.0:$PORT`
- **Health Check Path**: `/api/health/`
- **Environment Variables**: `DEBUG=False`, auto-generated `SECRET_KEY`, `ALLOWED_HOSTS=.onrender.com`, `MODEL_DIR=demo_model`, `PYTHON_VERSION=3.12.8`

### Heroku
Uses `Procfile` and `runtime.txt`:

```bash
heroku create <your-app-name>
heroku config:set DEBUG=False SECRET_KEY="<generated-key>" ALLOWED_HOSTS=".herokuapp.com" MODEL_DIR="demo_model"
git push heroku main
```

### Docker
`Dockerfile` uses a multi-stage `python:3.12-slim` build, runs `collectstatic` at build time, executes as non-root user `appuser`, exposes port `8000`, and defines a `HEALTHCHECK` against `/api/health/`:

```bash
docker build -t movie-recommender .
docker run -p 8000:8000 \
  -e SECRET_KEY="replace-with-generated-key" \
  -e ALLOWED_HOSTS="localhost,127.0.0.1" \
  movie-recommender
```

> Note: Neither Docker build execution nor cloud deployment has been executed in this repository's local verification environment; verify both on your target host before publishing a live URL. Also confirm `requirements.txt` wheel availability if deploying on Python `3.12`.

---

## Security Considerations

- **No Hardcoded Secrets**: `SECRET_KEY` is read strictly from environment variables. Starting with `DEBUG=False` and no `SECRET_KEY` raises `ImproperlyConfigured`; `DEBUG=True` generates an ephemeral key per process and logs a warning.
- **Production Hardening (`DEBUG=False`)**: Enables `SECURE_CONTENT_TYPE_NOSNIFF`, `SESSION_COOKIE_SECURE`, `CSRF_COOKIE_SECURE`, `X_FRAME_OPTIONS="DENY"`, and `SECURE_PROXY_SSL_HEADER=("HTTP_X_FORWARDED_PROTO", "https")`. Configure `SECURE_SSL_REDIRECT` and `SECURE_HSTS_SECONDS` at your reverse proxy or load balancer once HTTPS is confirmed.
- **No Unsafe Deserialisation at Serving Time**: Pickle files (`*.pkl`) are never loaded by the web application; serving loads only JSON, snappy Parquet, and memory-mapped NumPy numeric arrays validated against `config.json`.
- **Safe External Links & CSRF Protection**: Form submissions are protected by Django's `CsrfViewMiddleware`. All outbound Google and IMDb links use `target="_blank" rel="noopener noreferrer"`.
- **Container Isolation**: The Docker runtime image runs as an unprivileged system user (`appuser`) and excludes `.env`, raw datasets, and retraining pickles via `.dockerignore`.
- **Safe Error Handling**: Internal exception details are written only to server logs; API and HTML responses never leak tracebacks.

---

## Future Enhancements

The following capabilities are **planned** and not yet implemented:
- Rebuild `demo_model/` from the full Kaggle TMDB Movies CSV to populate real TMDB poster paths, vote counts, and IMDb IDs across thousands of films.
- Add dense semantic embeddings (for example, sentence-transformers) alongside TF-IDF + SVD to capture deeper plot similarity.
- Explore hybrid collaborative filtering using public rating datasets (such as MovieLens).
- Add response caching (for example, in-memory LRU or Redis) for repeated popular queries under higher concurrency.
- Add a CI workflow running `pytest` and `ruff check .` on pull requests.

---

## Contribution Guidelines

1. Fork the repository and create a feature branch from `main`.
2. Keep changes focused, modular, type-hinted, and aligned with existing conventions (`ruff` line length `100`).
3. Add or update unit/integration tests under `tests/` for behavioural changes.
4. Run both checks before opening a pull request:
   ```bash
   pytest -v
   ruff check .
   ```
5. Do not commit secrets (`.env`), virtual environments, large raw datasets (`data/raw/`), or retraining pickle artifacts (`*.pkl`).

---

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for full details.

---

## Author

**Sriramprasath R**
- GitHub: [github.com/sriramprasath1209](https://github.com/sriramprasath1209)
- LinkedIn: [linkedin.com/in/sriramprasath-r-533477358](https://www.linkedin.com/in/sriramprasath-r-533477358)

Developed as the third project of the CodSoft AI Virtual Internship.
