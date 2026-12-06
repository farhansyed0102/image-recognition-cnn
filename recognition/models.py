from django.db import models


class ImagePrediction(models.Model):
    image = models.ImageField(upload_to="predictions/%Y/%m/%d")
    predicted_label = models.CharField(max_length=50)
    confidence = models.FloatField()
    probabilities = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    @property
    def confidence_percent(self):
        return f"{self.confidence:.1%}"

    def __str__(self):
        return f"{self.predicted_label} ({self.confidence_percent})"
