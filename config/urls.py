"""Root URL configuration for the Content-Based Movie Recommendation System."""

from django.urls import include, path

from recommender import views as recommender_views

urlpatterns = [
    path("", include("recommender.urls")),
]

handler404 = recommender_views.handle_not_found
handler500 = recommender_views.handle_server_error
