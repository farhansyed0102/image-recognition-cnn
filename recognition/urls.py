from django.urls import path

from . import views


urlpatterns = [
    path("", views.home, name="home"),
    path("upload/", views.upload_image, name="upload"),
    path("sample/", views.sample_prediction, name="sample"),
    path("history/", views.history, name="history"),
    path("about/", views.about, name="about"),
]
