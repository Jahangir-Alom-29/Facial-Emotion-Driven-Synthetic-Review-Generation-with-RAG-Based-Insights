from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('capture/', views.capture_emotion, name='capture_emotion'),
    path('process-capture/', views.process_capture, name='process_capture'),
    path('admin/', views.admin_dashboard, name='admin_dashboard'),
    path('summary/', views.movie_summary, name='movie_summary'),
    path('api/statistics/', views.get_review_statistics, name='get_statistics'),
]