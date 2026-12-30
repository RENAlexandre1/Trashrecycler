import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt

from loadDataset import get_dataloaders
from model import SimpleConvNet

def main():
    # 2. Setup device (GPU if available, otherwise CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 3. Load dataset from loadDataset.py
    EPOCHS = 15
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001

    train_loader, val_loader, test_loader, class_names, mean, std = get_dataloaders(
        batch_size=BATCH_SIZE,
        use_imagenet_stats=False,  # False since we are training from scratch
    )
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")

    # 4. Initialize model, loss function, and optimizer
    model = SimpleConvNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Track metrics for plotting
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    # 5. Training & Validation Loop
    for epoch in range(EPOCHS):
        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        # --- Validation Phase ---
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_running_loss / val_total
        val_acc = 100.0 * val_correct / val_total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
        )

    # 6. Final Evaluation on the Test Set
    model.eval()
    test_loss_sum = 0.0
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            test_loss_sum += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()

    test_loss = test_loss_sum / test_total
    test_acc = 100.0 * test_correct / test_total
    print(f"\n--- Final Test Results ---")
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.2f}%")

    # Save complete checkpoint for later use
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "num_classes": num_classes,
        "img_size": (384, 512),
        # Match what you used during training (ImageNet stats if use_imagenet_stats=True)
        "mean": mean,
        "std": std,
    }
    torch.save(checkpoint, "simple_convnet_checkpoint.pth")
    print("Full checkpoint saved to simple_convnet_checkpoint.pth")

    # 7. Plot Error (Loss) and Correct (Accuracy) Graphs
    epochs_range = range(1, EPOCHS + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left plot: Loss (Error)
    ax1.plot(epochs_range, history["train_loss"], label="Train Loss", marker="o")
    ax1.plot(epochs_range, history["val_loss"], label="Val Loss", marker="o")
    ax1.set_title("Model Error (Loss)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    # Right plot: Accuracy (Correct)
    ax2.plot(epochs_range, history["train_acc"], label="Train Accuracy", marker="o")
    ax2.plot(epochs_range, history["val_acc"], label="Val Accuracy", marker="o")
    ax2.axhline(y=test_acc, color="green", linestyle="--", label=f"Test Acc ({test_acc:.1f}%)")
    ax2.set_title("Model Correct (Accuracy)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("training_curves.png")  # Also saves a copy to disk
    plt.show()


if __name__ == "__main__":
    main()
