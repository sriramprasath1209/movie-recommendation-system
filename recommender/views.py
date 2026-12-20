"""Django views for the HTML interface and JSON API endpoints."""

from __future__ import annotations

import logging
from typing import Any

from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_http_methods

from recommender.engine import get_recommender
from recommender.exceptions import (
    InvalidQueryError,
    ModelLoadError,
    ModelNotReadyError,
    MovieNotFoundError,
)

logger = logging.getLogger(__name__)

DEFAULT_RECOMMENDATION_COUNT = 15
DEFAULT_SEARCH_LIMIT = 8


def _wants_json(request: HttpRequest) -> bool:
    """Return True when the caller requests JSON via query string or Accept header."""
    if request.GET.get("format", "").strip().lower() == "json":
        return True
    accept = request.headers.get("Accept", "")
    if "application/json" in accept and "text/html" not in accept:
        return True
    return False


def _base_context(model_status: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_status": model_status,
        "query": "",
        "result": None,
        "error_message": None,
        "error_code": None,
        "suggestions": [],
        "is_loading": model_status.get("status") == "loading",
        "is_model_error": model_status.get("status") == "error",
    }


@require_http_methods(["GET", "POST"])
def home(request: HttpRequest) -> HttpResponse:
    """Serve the home page, recommendation results HTML, or JSON payload."""
    recommender = get_recommender()
    model_status = recommender.get_status()

    raw_query = (
        request.POST.get("title")
        or request.POST.get("q")
        or request.GET.get("title")
        or request.GET.get("q")
        or ""
    )
    query = raw_query.strip()
    wants_json = _wants_json(request)

    if not query:
        if wants_json:
            status_code = 200 if model_status["status"] == "ready" else 503
            return JsonResponse(
                {
                    "status": model_status["status"],
                    "movies": model_status["movies"],
                    "message": "Provide a movie title via ?q=<title> or POST title=<title>.",
                },
                status=status_code,
            )
        return render(request, "recommender/index.html", _base_context(model_status))

    context = _base_context(model_status)
    context["query"] = query

    try:
        result = recommender.recommend(query, n=DEFAULT_RECOMMENDATION_COUNT)
        if wants_json:
            return JsonResponse(result, status=200)
        context["result"] = result
        return render(request, "recommender/index.html", context, status=200)

    except ModelNotReadyError as exc:
        if wants_json:
            return JsonResponse(
                {
                    "error": "model_loading",
                    "message": str(exc),
                    "model_status": model_status,
                },
                status=503,
            )
        context["is_loading"] = True
        context["error_code"] = "model_loading"
        context["error_message"] = str(exc)
        return render(request, "recommender/index.html", context, status=503)

    except ModelLoadError as exc:
        logger.error("Recommendation request failed because model failed to load: %s", exc)
        if wants_json:
            return JsonResponse(
                {
                    "error": "model_error",
                    "message": "Recommendation model is unavailable. Verify MODEL_DIR configuration.",
                },
                status=503,
            )
        context["is_model_error"] = True
        context["error_code"] = "model_error"
        context["error_message"] = (
            "The recommendation engine could not load its model artifacts. "
            "Please check the server logs and MODEL_DIR setting."
        )
        return render(request, "recommender/index.html", context, status=503)

    except InvalidQueryError as exc:
        if wants_json:
            return JsonResponse(
                {"error": "invalid_query", "message": str(exc)},
                status=400,
            )
        context["error_code"] = "invalid_query"
        context["error_message"] = str(exc)
        return render(request, "recommender/index.html", context, status=400)

    except MovieNotFoundError as exc:
        if wants_json:
            return JsonResponse(
                {
                    "error": "movie_not_found",
                    "message": f"No movie found matching '{exc.query}'.",
                    "query": exc.query,
                    "suggestions": exc.suggestions,
                },
                status=404,
            )
        context["error_code"] = "movie_not_found"
        context["error_message"] = f"No movie found matching '{exc.query}'."
        context["suggestions"] = exc.suggestions
        return render(request, "recommender/index.html", context, status=404)

    except Exception:
        logger.exception("Unexpected error while computing recommendations for %r", query)
        if wants_json:
            return JsonResponse(
                {
                    "error": "internal_error",
                    "message": "An unexpected error occurred while processing your request.",
                },
                status=500,
            )
        context["error_code"] = "internal_error"
        context["error_message"] = (
            "An unexpected error occurred while generating recommendations. Please try again."
        )
        return render(request, "recommender/index.html", context, status=500)


@require_GET
def api_search(request: HttpRequest) -> JsonResponse:
    """Return up to 8 autocomplete suggestions matching ``?q=``."""
    query = request.GET.get("q", "").strip()
    if len(query) < 1:
        return JsonResponse({"query": "", "count": 0, "results": []}, status=200)

    recommender = get_recommender()
    model_status = recommender.get_status()

    try:
        results = recommender.search_titles(query, limit=DEFAULT_SEARCH_LIMIT)
        return JsonResponse(
            {"query": query, "count": len(results), "results": results},
            status=200,
        )
    except ModelNotReadyError as exc:
        return JsonResponse(
            {
                "error": "model_loading",
                "message": str(exc),
                "model_status": model_status,
                "results": [],
            },
            status=503,
        )
    except ModelLoadError:
        return JsonResponse(
            {
                "error": "model_error",
                "message": "Recommendation model is unavailable.",
                "results": [],
            },
            status=503,
        )
    except Exception:
        logger.exception("Unexpected error during autocomplete search for %r", query)
        return JsonResponse(
            {
                "error": "internal_error",
                "message": "Unable to complete search request.",
                "results": [],
            },
            status=500,
        )


@require_GET
def api_model_status(request: HttpRequest) -> JsonResponse:
    """Report current background model loading progress and readiness."""
    recommender = get_recommender()
    status_payload = recommender.get_status()
    return JsonResponse(status_payload, status=200)


@require_GET
def api_health(request: HttpRequest) -> JsonResponse:
    """Lightweight health check endpoint for Render, Heroku, and Docker."""
    recommender = get_recommender()
    status_payload = recommender.get_status()
    return JsonResponse(
        {
            "status": "ok",
            "model_status": status_payload["status"],
            "movies": status_payload["movies"],
        },
        status=200,
    )


def handle_not_found(request: HttpRequest, exception: Exception | None = None) -> HttpResponse:
    """Friendly 404 handler returning JSON for API paths and HTML otherwise."""
    if request.path.startswith("/api/") or _wants_json(request):
        return JsonResponse(
            {"error": "not_found", "message": "The requested resource was not found."},
            status=404,
        )
    recommender = get_recommender()
    context = _base_context(recommender.get_status())
    context["error_code"] = "not_found"
    context["error_message"] = "The requested page could not be found."
    return render(request, "recommender/index.html", context, status=404)


def handle_server_error(request: HttpRequest) -> HttpResponse:
    """Friendly 500 handler returning JSON for API paths and HTML otherwise."""
    if request.path.startswith("/api/") or _wants_json(request):
        return JsonResponse(
            {"error": "internal_error", "message": "An unexpected server error occurred."},
            status=500,
        )
    recommender = get_recommender()
    context = _base_context(recommender.get_status())
    context["error_code"] = "internal_error"
    context["error_message"] = "An unexpected server error occurred. Please try again later."
    return render(request, "recommender/index.html", context, status=500)
