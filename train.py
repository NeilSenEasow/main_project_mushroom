# -*- coding: utf-8 -*-
"""
train.py

This script trains a convolutional neural network for mushroom disease classification.
It uses transfer learning with a pre-trained ResNet18 model, data augmentation,
a learning rate scheduler, and saves the best model based on validation accuracy.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import os
import glob
import yaml
import time
import copy

# --- 1. Custom Dataset Class for Roboflow Structure ---
# This class is well-designed for your data structure and remains unchanged.
class RoboflowDataset(Dataset):
    def __init__(self, root_dir, phase, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        # The glob pattern should match the image files in your dataset structure
        self.image_paths = sorted(glob.glob(os.path.join(self.root_dir, phase, "images", "*.jpg")))
        
        with open(os.path.join(self.root_dir, "data.yaml"), 'r') as f:
            data_yaml = yaml.safe_load(f)
            self.class_names = data_yaml['names']
            self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        
        self.labels = []
        for img_path in self.image_paths:
            label_filename = os.path.basename(img_path).replace(".jpg", ".txt")
            label_path = os.path.join(self.root_dir, phase, "labels", label_filename)
            try:
                with open(label_path, 'r') as f:
                    line = f.readline()
                    # YOLO format is <class_id> <x_center> <y_center> <width> <height>
                    class_idx = int(line.split()[0])
                    self.labels.append(class_idx)
            except FileNotFoundError:
                print(f"Warning: Label file not found for {img_path}")
                # Handle missing labels if necessary, e.g., by skipping the image
                # For now, we'll assume all images have corresponding labels

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

# --- 2. Configuration and Setup ---
DATA_DIR = 'dataset'
NUM_CLASSES = 2 # Healthy, Affected
BATCH_SIZE = 16 # Increased batch size for more stable gradients
NUM_EPOCHS = 20 # Increased epochs for better convergence
LEARNING_RATE = 0.001

# Set the device to GPU if available, otherwise CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- 3. Data Augmentation and Transformations ---
# More extensive data augmentation for the training set to improve model generalization.
# Validation and test sets only get basic resizing and normalization.
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'valid': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# --- 4. Load Datasets and Create Dataloaders ---
print("Loading datasets...")
image_datasets = {
    x: RoboflowDataset(root_dir=DATA_DIR, phase=x, transform=data_transforms.get(x))
    for x in ['train', 'valid']
}

dataloaders = {
    x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=(x=='train'), num_workers=2)
    for x in ['train', 'valid']
}

dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'valid']}
class_names = image_datasets['train'].class_names
print(f"Training data: {dataset_sizes['train']} images")
print(f"Validation data: {dataset_sizes['valid']} images")
print(f"Classes: {class_names}")

# --- 5. Model Setup using Transfer Learning (ResNet18) ---
print("Setting up the model...")
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Freeze all convolutional layers to retain pre-trained features
for param in model.parameters():
    param.requires_grad = False

# Replace the final layer (the classifier) to match our number of classes
num_ftrs = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_ftrs, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, len(class_names))
)

model = model.to(device)

# --- 6. Define Loss, Optimizer, and Scheduler ---
criterion = nn.CrossEntropyLoss()

# Only the parameters of the new final layer will be optimized
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)

# Learning rate scheduler: reduces LR by a factor of 0.1 every 7 epochs
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

# --- 7. Training Function with Checkpointing ---
def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
    start_time = time.time()

    # Track the best model's weights and accuracy
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch+1}/{num_epochs}')
        print('-' * 15)

        # Each epoch has a training and validation phase
        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()   # Set model to evaluate mode

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                # Forward pass
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # Backward pass + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # Statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase.capitalize()} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # Checkpoint: Save the model if validation accuracy has improved
            if phase == 'valid' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                print(f'✨ New best model found! Saving weights.')

        # Step the learning rate scheduler
        if phase == 'train':
            scheduler.step()

    time_elapsed = time.time() - start_time
    print(f'\nTraining complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'🏆 Best Validation Acc: {best_acc:.4f}')

    # Load best model weights
    model.load_state_dict(best_model_wts)
    return model

# --- 8. Execute Training and Save Model ---
if __name__ == '__main__':
    print("\nStarting model training...")
    trained_model = train_model(model, criterion, optimizer, scheduler, num_epochs=NUM_EPOCHS)
    
    # Save the best performing model
    save_path = 'mushroom_classifier_best.pth'
    torch.save(trained_model.state_dict(), save_path)
    print(f"\nBest model saved to {save_path}")