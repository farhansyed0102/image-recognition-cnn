from django.contrib import admin

from .models import ImagePrediction


@admin.register(ImagePrediction)
class ImagePredictionAdmin(admin.ModelAdmin):
    list_display = ("predicted_label", "confidence_percent", "created_at")
    list_filter = ("predicted_label", "created_at")
    search_fields = ("predicted_label",)
    readonly_fields = ("created_at",)
