from django import forms
from PIL import Image

from .models import ImagePrediction


class ImageUploadForm(forms.ModelForm):
    class Meta:
        model = ImagePrediction
        fields = ["image"]
        widgets = {
            "image": forms.FileInput(attrs={"accept": "image/*", "class": "file-input"}),
        }

    def clean_image(self):
        image = self.cleaned_data["image"]
        if image.size > 10 * 1024 * 1024:
            raise forms.ValidationError("Image size must be 10 MB or less.")
        try:
            with Image.open(image) as source:
                source.verify()
        except (OSError, ValueError) as error:
            raise forms.ValidationError("Upload a valid image file.") from error
        image.seek(0)
        return image
