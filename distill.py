# HW3-Task4: Knowledge Distillation using AugMix ResNet as the teacher model

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets
from torch.utils.data import DataLoader
import sys
import os
import csv

# Imports from local files
from parameters import get_params
from models.ResNet import ResNet, BasicBlock
from models.CNN import SimpleCNN # HW3-Task4: Added the student model from the previous homework
from train import get_transforms

def kd_loss_fn(student_logits, teacher_logits, labels, T=4.0, alpha=0.1):
    """
    Calculates the Knowledge Distillation loss.
    L = alpha * CE_Loss (hard) + (1 - alpha) * KL_Div (soft)
    """
    # Standard cross-entropy loss (Hard targets)
    ce_loss = F.cross_entropy(student_logits, labels)
    
    # KL Divergence loss (Soft targets from teacher)
    kl_loss = nn.KLDivLoss(reduction='batchmean')(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1)
    ) * (T * T) # Multiply by T^2 to scale gradients
    
    return (alpha * ce_loss) + ((1. - alpha) * kl_loss)

def train_student(teacher, student, dataloader, device, optimizer, T, alpha):
    teacher.eval() # Teacher is frozen
    student.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        student_logits = student(images)
        
        with torch.no_grad():
            teacher_logits = teacher(images)
            
        loss = kd_loss_fn(student_logits, teacher_logits, labels, T, alpha)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        preds = student_logits.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        
    return running_loss / len(dataloader), correct / total

@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        
    return correct / total

def main():
    try:
        sys_argv = sys.argv
        sys.argv = ['main.py', '--dataset', 'cifar10'] 
        params = get_params()
    except:
        params = {"dataset": "cifar10", "batch_size": 64, "device": "cpu"}
        
    device = torch.device(params.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    # 1. Load Data
    train_transform = get_transforms(params, train=True)
    test_transform = get_transforms(params, train=False)
    
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=params.get("batch_size", 64), shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=params.get("batch_size", 64), shuffle=False)

    # 2. Setup Teacher Model (AugMix ResNet)
    print("Loading Teacher Model (AugMix ResNet)...")
    teacher = ResNet(BasicBlock, params.get("resnet_layers", [2,2,2,2]), num_classes=10).to(device)
    teacher_path = "best_resnet_cifar10_ls0.1_augmix.pth"
    
    state_dict = torch.load(teacher_path, map_location=device)
    teacher.load_state_dict(state_dict["model_state_dict"] if "model_state_dict" in state_dict else state_dict)
    teacher.eval()

    # 3. Setup Student Model (SimpleCNN)
    print("Initializing Student Model (SimpleCNN)...")
    student = SimpleCNN(num_classes=10).to(device)
    
    # Parameters from the previous homework
    optimizer = optim.Adam(student.parameters(), lr=1e-3)
    TEMPERATURE = 4.0
    ALPHA = 0.1
    EPOCHS = 10 
    
    print(f"\nStarting Knowledge Distillation (Epochs: {EPOCHS}, Temp: {TEMPERATURE}, Alpha: {ALPHA})")
    print("-" * 50)
    
    best_acc = 0.0
    save_path = "best_student_cnn_kd_augmix.pth"
    csv_log_path = "distillation_metrics.csv"

    # Save the training history
    with open(csv_log_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Epoch", "Train_Loss", "Train_Accuracy", "Test_Accuracy"])

    # 4. Training Loop
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_student(teacher, student, train_loader, device, optimizer, TEMPERATURE, ALPHA)
        test_acc = evaluate(student, test_loader, device)
        
        print(f"Epoch [{epoch}/{EPOCHS}] | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
        
        # Save the training history
        with open(csv_log_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([epoch, f"{train_loss:.4f}", f"{train_acc:.4f}", f"{test_acc:.4f}"])

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(student.state_dict(), save_path)
            
    print("-" * 50)
    print(f"Distillation complete. Best student accuracy: {best_acc:.4f}")
    print(f"(For comparison: previous HW SimpleCNN Distilled Accuracy was 72.65%)")

if __name__ == "__main__":
    main()