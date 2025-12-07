from django.urls import path
from . import views

app_name = 'screening'

urlpatterns = [
    path('', views.index, name='index'),  # GET request for the main page
    path('screen/', views.screen_resumes, name='screen_resumes'),  # POST request for screening
]