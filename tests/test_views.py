"""Integration tests for Django HTML and JSON API views."""

from __future__ import annotations

from django.test import Client

from recommender.engine import MovieRecommender


def test_ready_views_html_and_json(client: Client, ready_recommender: MovieRecommender) -> None:
    # Home page HTML
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Movie Recommendation System" in resp.content

    # Recommendation POST HTML
    post_resp = client.post("/", {"title": "Spirited Away"})
    assert post_resp.status_code == 200
    assert b"Movies like" in post_resp.content
    assert b"Showing 15 similar films" in post_resp.content

    # JSON via ?format=json
    json_resp = client.get("/?q=Inception&format=json")
    assert json_resp.status_code == 200
    payload = json_resp.json()
    assert payload["matched_title"] == "Inception"
    assert payload["count"] == 15

    # JSON via Accept header
    accept_resp = client.get("/?q=Inception", HTTP_ACCEPT="application/json")
    assert accept_resp.status_code == 200
    assert accept_resp.json()["matched_title"] == "Inception"

    # Autocomplete search
    search_resp = client.get("/api/search/?q=spirit")
    assert search_resp.status_code == 200
    search_data = search_resp.json()
    assert search_data["count"] >= 1
    assert search_data["results"][0]["title"] == "Spirited Away"

    # Model status ready
    status_resp = client.get("/api/model-status/")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "ready"
    assert status_resp.json()["progress"] == 100

    # Health check
    health_resp = client.get("/api/health/")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"


def test_loading_state_returns_503_for_json_and_progress_bar_on_home(
    client: Client, loading_recommender: MovieRecommender
) -> None:
    # Home renders cleanly with loading progress bar
    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert b'id="loading-panel"' in home_resp.content
    assert b'data-status="loading"' in home_resp.content

    # Model status reports loading
    status_resp = client.get("/api/model-status/")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "loading"

    # Search and JSON recommendation endpoints return 503 while loading
    search_resp = client.get("/api/search/?q=spirit")
    assert search_resp.status_code == 503
    assert search_resp.json()["error"] == "model_loading"

    rec_resp = client.get("/?q=Inception&format=json")
    assert rec_resp.status_code == 503
    assert rec_resp.json()["error"] == "model_loading"


def test_error_responses_not_found_and_too_short(
    client: Client, ready_recommender: MovieRecommender
) -> None:
    short_resp = client.get("/?q=a&format=json")
    assert short_resp.status_code == 400
    assert short_resp.json()["error"] == "invalid_query"

    missing_resp = client.get("/?q=zzzzqqqqxxxxnonexistent&format=json")
    assert missing_resp.status_code == 404
    assert missing_resp.json()["error"] == "movie_not_found"

    missing_html = client.get("/?q=zzzzqqqqxxxxnonexistent")
    assert missing_html.status_code == 404
    assert b"No movie found matching" in missing_html.content
