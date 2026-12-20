"""URL routes for the recommender web UI and JSON API endpoints."""

from django.urls import path

from recommender import views

app_name = "recommender"

urlpatterns = [
    path("", views.home, name="home"),
    path("api/search/", views.api_search, name="api_search"),
    path("api/model-status/", views.api_model_status, name="api_model_status"),
    path("api/health/", views.api_health, name="api_health"),
]
