import argparse

from image_recognition.model import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet50 on the IdenProf dataset.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    args = parser.parse_args()
    train_model(epochs=args.epochs, steps_per_epoch=args.steps_per_epoch)


if __name__ == "__main__":
    main()
