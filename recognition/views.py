from django.contrib import messages
from django.shortcuts import redirect, render
from PIL import Image

from image_recognition.model import ImageClassifier
from .forms import ImageUploadForm
from .models import ImagePrediction


_classifier = None


def get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = ImageClassifier()
    return _classifier


def home(request):
    return render(request, "home.html")


def about(request):
    return render(request, "about.html")


def upload_image(request):
    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            record = form.save(commit=False)
            try:
                with Image.open(record.image) as source:
                    prediction = get_classifier().predict(source)
            except (OSError, ValueError):
                form.add_error("image", "The uploaded image could not be read.")
            else:
                record.predicted_label = prediction.label
                record.confidence = prediction.confidence
                record.probabilities = prediction.probabilities
                record.save()
                messages.success(request, "Image processed successfully.")
                return render(
                    request,
                    "upload.html",
                    {"form": ImageUploadForm(), "prediction": prediction, "record": record},
                )
    else:
        form = ImageUploadForm()
    return render(request, "upload.html", {"form": form})


def history(request):
    records = ImagePrediction.objects.all()[:100]
    return render(request, "history.html", {"records": records})


def sample_prediction(request):
    from pathlib import Path
    from django.conf import settings

    sample_path = Path(settings.BASE_DIR) / "samples" / "doctor.jpg"
    if not sample_path.is_file():
        messages.info(request, "Train the model first to generate sample images.")
        return redirect("upload")
    with Image.open(sample_path) as source:
        prediction = get_classifier().predict(source)
    from django.core.files import File

    record = ImagePrediction(
        predicted_label=prediction.label,
        confidence=prediction.confidence,
        probabilities=prediction.probabilities,
    )
    with sample_path.open("rb") as source:
        record.image.save(sample_path.name, File(source), save=True)
    return render(
        request,
        "upload.html",
        {"form": ImageUploadForm(), "prediction": prediction, "record": record},
    )
