# Content-Based Movie Recommendation System

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-6.1-092E20?style=flat-square&logo=django&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

A production-oriented, content-based **Movie Recommendation System** built with Django, scikit-learn, NLTK, NumPy, and PyArrow. Developed as the third project of the **CodSoft AI Virtual Internship**.

![Application Screenshot](docs/screenshots/hero-placeholder.png)

> Live Demo: `[Add deployed Render / Heroku URL here]`

## Overview and Problem Statement

With thousands of released films across genres, studios, and decades, finding titles aligned with a viewer's specific taste is time-consuming. Collaborative filtering systems also struggle with cold-start items that lack user interaction history.

This system solves that problem using **content-based filtering**: every film is represented mathematically from its metadata (genres, keywords, studios, countries, plot overview, and tagline), compressed into a dense latent vector space via TruncatedSVD, and indexed into precomputed cosine-similarity neighbour tables for instantaneous, memory-efficient web serving.

## Key Features

- **Genuine ML Pipeline**: TF-IDF n-gram vectorisation, `TruncatedSVD` dimensionality reduction, L2 normalisation, and chunked cosine similarity nearest-neighbour search.
- **Offline / Online Separation**: Heavy training runs offline in `training/train.py`; the web server loads only compact precomputed artifacts using read-only memory-mapped NumPy arrays (`mmap_mode="r"`).
- **Thread-Safe Background Loading**: `MovieRecommender` loads once per serving process in a background daemon thread launched from `AppConfig.ready()` (guarded against Django's dev autoreloader).
- **Forgiving Title Matching**: Ordered lookup (`exact` -> `prefix` via `bisect` -> `substring` -> `fuzzy` via `difflib.get_close_matches`) with "Did you mean" alternatives.
- **Accessible Dark Interface**: Formal, emoji-free dark UI featuring debounced (250 ms) ARIA combobox autocomplete, keyboard navigation, cold-start model loading progress bar, responsive 5/3/2-column card grid, similarity percentage bars, SVG poster fallback, and external Google and IMDb links.
- **Production-Ready Deployment**: Configured for Gunicorn (`--workers 1 --threads 4`), WhiteNoise compressed manifest static files, Docker, Render, and Heroku.

## How It Works

```mermaid
flowchart LR
    subgraph Offline["Offline Pipeline (training/train.py)"]
        CSV["TMDB CSV"] --> Load["1. Load & Map Columns"]
        Load --> Filter["2. Filter (Released, Min Votes, Dedup)"]
        Filter --> Feat["3. Features (2x Genres, Multi-word Norm, Stem)"]
        Feat --> Vec["4. TF-IDF (1,2-gram) -> SVD -> L2 Norm"]
        Vec --> Nbr["5. Chunked Cosine Top-50 (1024-row blocks)"]
    end

    subgraph Artifacts["demo_model/ (MODEL_DIR)"]
        PQ["movie_metadata.parquet"]
        IDX["neighbors_idx.npy (int32)"]
        SCR["neighbors_scores.npy (float32)"]
        MAP["title_to_idx.json"]
        CFG["config.json"]
    end

    subgraph Online["Online Serving (Django + Gunicorn 1w/4t)"]
        BG["AppConfig.ready() Thread"] --> Eng["MovieRecommender (mmap_mode='r')"]
        Eng --> Match["Exact -> Prefix -> Substring -> Fuzzy"]
        Match --> API["/, /api/search/, /api/model-status/, /api/health/"]
    end

    Nbr --> IDX
    Nbr --> SCR
    Filter --> PQ
    Filter --> MAP
    Vec --> CFG
    Artifacts --> BG
```

### Mathematical Formulation

1. **Feature Representation**: For each movie, metadata is concatenated with genres repeated twice (higher thematic weight), keywords, normalised studio and country tokens (e.g., `Warner Bros.` -> `warnerbros`), plot overview, and tagline. Tokens are lowercased, cleaned, and stemmed with NLTK's `SnowballStemmer` (cached with `functools.lru_cache`).
2. **TF-IDF (1,2-gram, sublinear TF)**:
   $$\text{tfidf}(t, d) = \bigl(1 + \log \text{tf}(t, d)\bigr) \cdot \log \frac{1 + N}{1 + \text{df}(t)}$$
3. **Dimensionality Reduction (`TruncatedSVD`)**: Reduces sparse TF-IDF vectors into a compact dense latent space (up to 500 dimensions, capped for small corpora).
4. **Cosine Similarity on L2-Normalised Vectors**: After applying `Normalizer`, each vector satisfies $\|\mathbf{u}\|_2 = 1$, so cosine similarity simplifies to a matrix dot product:
   $$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = \mathbf{u} \cdot \mathbf{v}$$

### Why Chunked Computation and Memory Mapping Matter

- **Chunking (1,024-row blocks)**: Computing a full $N \times N$ similarity matrix for 100,000 films requires ~40 GB of float32 RAM. Processing 1,024 query rows at a time and extracting only the top 50 neighbours via `np.argpartition` reduces peak memory to a few hundred megabytes.
- **Memory Mapping (`mmap_mode="r"`)**: At serving time, `neighbors_idx.npy` and `neighbors_scores.npy` are memory-mapped read-only so the OS pages only required slices into RAM, keeping startup fast and memory overhead minimal.

## Tech Stack

| Layer | Technology |
| --- | --- |
| Backend | Django, Gunicorn (`1 worker, 4 threads`), WhiteNoise |
| ML / NLP | scikit-learn (`TfidfVectorizer`, `TruncatedSVD`, `Normalizer`), NLTK (`SnowballStemmer`) |
| Data / Storage | NumPy (`mmap_mode="r"`), pandas, PyArrow (Parquet, snappy) |
| Frontend | Django templates, vanilla JavaScript, custom CSS (Inter font, inline SVG icons) |
| Testing & Quality | pytest, pytest-django, ruff |
| Deployment | Docker (multi-stage non-root), Render (`render.yaml`), Heroku (`Procfile`) |

## Dataset Source and Attribution

The training pipeline accepts any TMDB-shaped CSV (for example, the Kaggle TMDB Movies Dataset containing columns such as `title`, `overview`, `genres`, `keywords`, `production_companies`, `production_countries`, `vote_average`, `vote_count`, `release_date`, `status`, `tagline`, `poster_path`, and `imdb_id`). Column aliases are centralised in `training/columns.py`.

> **Sample Dataset Notice**: The committed `demo_model/` artifacts in this repository were trained on `data/sample/combined_movies.csv` (604 raw rows, **600 movies** after filtering), combining the synthetic sample dataset `data/sample/tmdb_sample.csv`, the user-provided 111-movie catalog `data/sample/user_movies_111.csv`, and 187 curated South Indian films across `data/sample/south_indian_movies.csv` and `data/sample/south_indian_movies_extra.csv` (Tamil, Telugu, Malayalam, and Kannada). Before deploying to production with full TMDB poster URLs and vote counts, download the full TMDB CSV into `data/raw/` and rebuild `demo_model/`.

**TMDB Attribution**: This product uses the TMDB API but is not endorsed or certified by TMDB.

## Project Structure

```text
movie-recommender/
├── manage.py
├── requirements.txt
├── pyproject.toml
├── Procfile
├── Dockerfile
├── render.yaml
├── runtime.txt
├── .env.example
├── .gitignore
├── README.md
├── LICENSE
├── config/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── recommender/
│   ├── apps.py
│   ├── engine.py
│   ├── matching.py
│   ├── links.py
│   ├── views.py
│   ├── urls.py
│   ├── exceptions.py
│   ├── templates/recommender/
│   └── static/recommender/
├── training/
│   ├── train.py
│   ├── columns.py
│   ├── features.py
│   ├── neighbours.py
│   ├── evaluate.py
│   └── generate_sample.py
├── demo_model/
├── data/{raw,sample}/
├── tests/
└── docs/screenshots/
```

## Quick Start

The precomputed `demo_model/` artifacts are committed to the repository, so a fresh clone runs immediately with no training step required:

```bash
git clone https://github.com/sriramprasath1209/movie-recommendation-system.git
cd movie-recommendation-system
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python manage.py collectstatic --noinput
python manage.py runserver
```

Visit `http://127.0.0.1:8000/`.

To run with the production WSGI server locally:

```bash
gunicorn config.wsgi --workers 1 --threads 4 --bind 127.0.0.1:8000
```

## Retraining on the Full TMDB Dataset

1. Download a TMDB Movies CSV from Kaggle (requires login) and place it in `data/raw/`.
2. Run the 5-stage offline training pipeline:

```bash
python training/train.py \
  --csv data/raw/tmdb_movies.csv \
  --min-votes high \
  --max-features 15000 \
  --output models/mine
```

Available `--min-votes` presets: `low` (5 votes), `medium` (50 votes), `high` (500 votes, default).

3. Evaluate the newly trained model:

```bash
python training/evaluate.py --model-dir models/mine --sample-size 200
```

4. Serve the custom model via `MODEL_DIR`:

```bash
MODEL_DIR=models/mine python manage.py runserver
```

Retraining-only pickle artifacts (`tfidf_vectorizer.pkl`, `svd_model.pkl`) are written for reproducibility and are git-ignored; the web application never loads them.

## API Reference

### `GET /api/health/`
```json
{
  "status": "ok",
  "model_status": "ready",
  "movies": 328
}
```

### `GET /api/model-status/`
```json
{
  "status": "ready",
  "progress": 100,
  "movies": 328,
  "message": "Ready (328 movies loaded in 34 ms)."
}
```

### `GET /api/search/?q=spirit`
Returns up to 8 autocomplete suggestions (HTTP `503` while the model is still loading).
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

### `GET /?q=Spirited+Away&format=json` (or `Accept: application/json`)
Returns the matched query film metadata and 15 ranked recommendations (HTTP `404` when not found, `400` when shorter than 2 characters, `503` while loading).

```json
{
  "query": "Spirited Away",
  "matched_title": "Spirited Away",
  "match_type": "exact",
  "did_you_mean": [],
  "count": 15,
  "recommendations": [
    {
      "rank": 1,
      "title": "Kiki's Delivery Service",
      "year": 1989,
      "rating": 7.8,
      "vote_count": 3950,
      "genres": ["Animation", "Family", "Fantasy"],
      "similarity": 58.8,
      "similarity_int": 59,
      "poster_url": "/static/recommender/img/placeholder-poster.svg",
      "google_url": "https://www.google.com/search?q=Kiki%27s+Delivery+Service+1989+movie",
      "imdb_url": "https://www.imdb.com/title/tt0097814/"
    }
  ]
}
```

## Evaluation Results

Evaluated via `training/evaluate.py` on `demo_model/` (`combined_tmdb_600`, 600 movies, random sample `n = 300`):

| Metric | Score |
| --- | --- |
| Genre-overlap Precision@5 | 0.9980 |
| Genre-overlap Precision@10 | 0.9953 |
| Genre-overlap Precision@15 | 0.9893 |
| Mean Jaccard Genre Similarity@15 | 0.6892 |
| Intra-list Diversity@15 | 0.4163 |
| Catalog Coverage@15 | 0.9967 |

Full output including qualitative top-5 sanity checks is stored in `demo_model/eval.json`.

> Note: Metrics above reflect the 600-movie combined sample catalog (`tmdb_sample.csv` + `user_movies_111.csv` + `south_indian_movies.csv` + `south_indian_movies_extra.csv`). Expect lower precision and broader diversity scores on the full Kaggle TMDB dataset.

## Testing and Linting

```bash
pytest -v
ruff check .
```

The test suite covers feature extraction (2x genre repetition, stemming, entity normalisation, null handling), filtering rules (min-votes presets, released-only, deduplication, malformed CSV rows), chunked vs. brute-force top-k equivalence, matcher ordering, mmap read-only safety, URL builders, view status codes (200/400/404/503), and corrupt/missing `MODEL_DIR` error handling.

## Deployment

### Render
The included `render.yaml` blueprint configures:
- **Build Command**: `pip install -r requirements.txt && python manage.py collectstatic --noinput`
- **Start Command**: `gunicorn config.wsgi --workers 1 --threads 4 --bind 0.0.0.0:$PORT`
- **Health Check Path**: `/api/health/`
- **Environment Variables**: `SECRET_KEY` (generated), `DEBUG=False`, `ALLOWED_HOSTS=.onrender.com`, `MODEL_DIR=demo_model`

### Heroku
```bash
heroku create your-app-name
heroku config:set DEBUG=False SECRET_KEY="$(python -c 'from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())')" ALLOWED_HOSTS=".herokuapp.com" MODEL_DIR="demo_model"
git push heroku main
```

### Docker
```bash
docker build -t movie-recommender .
docker run -p 8000:8000 -e SECRET_KEY="replace-with-random-key" -e ALLOWED_HOSTS="localhost,127.0.0.1" movie-recommender
```

### Pre-Deployment Checklist
- No secrets committed (`.env` ignored, `.env.example` updated)
- `DEBUG=False` and explicit `ALLOWED_HOSTS` configured in host environment
- `demo_model/` committed and compact (under 30 MB)
- Verified `collectstatic --noinput` and Gunicorn (`1 worker, 4 threads`)
- Rebuilt `demo_model/` from full TMDB CSV for public portfolio deployment

## Git Workflow Commands

```bash
git init
git add .
git commit -m "feat: implement content-based movie recommendation system"
git branch -M main
git remote add origin https://github.com/sriramprasath1209/movie-recommendation-system.git
git push -u origin main
```

## Limitations and Future Work

- **Content-only signal**: Does not incorporate individual user watch histories or ratings (hybrid collaborative filtering with MovieLens could improve personalisation).
- **Bag-of-n-grams semantics**: TF-IDF + SVD captures lexical overlap well, though dense transformer embeddings (e.g., sentence-transformers) can better capture subtle thematic similarity.
- **No persistent user profiles**: Adding optional saved lists and feedback loops would enable session-aware recommendations.
- **Response caching**: Adding LRU/Redis caching on popular queries would further reduce latency under high traffic.

## Author

**Sriramprasath R**
- GitHub: [github.com/sriramprasath1209](https://github.com/sriramprasath1209)
- LinkedIn: [linkedin.com/in/sriramprasath-r-533477358](https://www.linkedin.com/in/sriramprasath-r-533477358)

Built as the third project of the **CodSoft AI Virtual Internship**. Licensed under the [MIT License](LICENSE).
