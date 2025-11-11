from django.contrib import admin
from .models import MovieReview

@admin.register(MovieReview)
class MovieReviewAdmin(admin.ModelAdmin):
    list_display = ['movie_id', 'emotion', 'review_id', 'created_at']
    list_filter = ['movie_id', 'emotion', 'created_at']
    search_fields = ['movie_id', 'review_text', 'emotion']
    readonly_fields = ['created_at']
