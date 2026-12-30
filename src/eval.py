import torch
from torchvision import transforms
from PIL import Image

from train import SimpleConvNet  # Reuses your model class


def load_trained_model(checkpoint_path="simple_convnet_checkpoint.pth", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint safely
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # Rebuild model with the exact saved number of classes
    model = SimpleConvNet(num_classes=checkpoint["num_classes"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()  # Crucial: disables Dropout for inference

    # Rebuild the exact evaluation transform
    transform = transforms.Compose([
        transforms.Resize(tuple(checkpoint["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=checkpoint["mean"], std=checkpoint["std"]),
    ])

    return model, checkpoint["class_names"], transform, device


def predict_image(image_path, model, class_names, transform, device):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)  # Add batch dim: [1, 3, 384, 512]

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, dim=1)

    predicted_class = class_names[predicted_idx.item()]
    confidence_pct = confidence.item() * 100.0
    return predicted_class, confidence_pct


if __name__ == "__main__":
    # 1. Load model once
    model, class_names, transform, device = load_trained_model("simple_convnet_checkpoint.pth")
    print(f"Model loaded on {device} | Classes: {class_names}")

    # 2. Predict on a new image
    test_image_path = r"C:\Users\ralex\Desktop\ProjectTrash\test_sample.jpg"
    label, conf = predict_image(test_image_path, model, class_names, transform, device)
    print(f"Prediction: {label} ({conf:.2f}% confidence)")
