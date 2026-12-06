# Image Recognition Using Artificial Intelligence

A complete Django web application that recognizes ten professions from uploaded images using **ResNet50 transfer learning** and the public **IdenProf** dataset. The implementation follows the supplied Django source code and sample interface while updating older Keras APIs for TensorFlow 2.22.

## Features

- ResNet50 pretrained on ImageNet with a custom ten-class output layer
- Automatic IdenProf download and extraction
- 9,000 training images and 2,000 test images
- Image upload with type and 10 MB size validation
- Predicted profession, confidence, and top-three probabilities
- SQLite prediction history with image thumbnails
- Django admin interface for reviewing saved results
- Responsive orange/dark interface inspired by the supplied samples
- Training history, confusion matrix, per-class accuracy, and sample-prediction figures
- Saved Keras model for repeated predictions

## IdenProf classes

- Chef
- Doctor
- Engineer
- Farmer
- Firefighter
- Judge
- Mechanic
- Pilot
- Police
- Waiter

Dataset source: [IdenProf by Olafenwa Moses](https://github.com/OlafenwaMoses/IdenProf). Review the dataset's source and usage terms before publishing or using it in another application.

## Setup

Create an isolated environment and install the dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python manage.py migrate
```

The standard Python installer for Windows includes the SQLite support used by Django.

## Train and evaluate

```bash
python train_model.py
```

The default command trains for three epochs with 80 batches per epoch. To adjust training:

```bash
python train_model.py --epochs 5 --steps-per-epoch 100
```

The saved model is written to `model/idenprof_resnet50.keras`. Evaluation results and figures are written to `outputs/`.

The included baseline achieved **78.25% accuracy on all 2,000 IdenProf test images**.

## Run the web application

```bash
python main.py
```

Or use the standard Django command:

```bash
python manage.py runserver
```

Open **http://127.0.0.1:8000/**, upload an image, and select **Recognize Image**. Open the results page to review saved predictions.

For Django admin access, create a superuser and open **http://127.0.0.1:8000/admin/**:

```bash
python manage.py createsuperuser
```

## Project structure

```text
image-recognition-cnn/
├── config/                    # Django settings and root URLs
├── data/                      # Downloaded IdenProf dataset; excluded from Git
├── image_recognition/
│   └── model.py               # Dataset, ResNet50, training, inference
├── recognition/
│   ├── admin.py               # Admin result review
│   ├── forms.py               # Upload validation
│   ├── models.py              # Prediction-history model
│   ├── urls.py
│   └── views.py               # Home, upload, sample, history, about
├── static/style.css           # Orange/dark responsive interface
├── templates/                 # Django HTML templates
├── model/                     # Saved Keras model
├── outputs/                   # Evaluation JSON and figures
├── samples/                   # One test image per profession
├── main.py                    # Development-server entry point
├── manage.py                  # Django management commands
├── train_model.py             # Training command
└── requirements.txt
```

## Limitations

- The model recognizes only the ten IdenProf profession categories.
- Multiple people, unusual clothing, and images unlike the training distribution can reduce accuracy.
- Confidence is a model score, not a guarantee that a prediction is correct.
- This development application uses Django's development server and a development-only secret key; production deployment requires secure configuration.
