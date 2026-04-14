# HW3-Task5: Transferability of the adversarial samples

import torch
from torchvision import datasets
from torch.utils.data import DataLoader
import sys
import os
import csv

# Imports from local files
from parameters import get_params
from models.ResNet import ResNet, BasicBlock
from models.CNN import SimpleCNN
from train import get_transforms
from attacks import pgd_attack

def main():
    try:
        sys_argv = sys.argv
        sys.argv = ['main.py', '--dataset', 'cifar10'] 
        params = get_params()
    except:
        params = {"dataset": "cifar10", "batch_size": 64, "device": "cpu", 
                  "mean": [0.4914, 0.4822, 0.4465], "std": [0.2023, 0.1994, 0.2010]}
        
    device = torch.device(params.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    # CIFAR-10 Classes
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

    # 1. Load Test Data
    test_transform = get_transforms(params, train=False)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=params.get("batch_size", 64), shuffle=False)

    # 2. Load Teacher Model (AugMix ResNet)
    print("Loading Teacher Model (AugMix ResNet)...")
    teacher = ResNet(BasicBlock, params.get("resnet_layers", [2,2,2,2]), num_classes=10).to(device)
    teacher_path = "best_resnet_cifar10_ls0.1_augmix.pth"
    teacher.load_state_dict(torch.load(teacher_path, map_location=device)["model_state_dict"] if "model_state_dict" in torch.load(teacher_path, map_location=device) else torch.load(teacher_path, map_location=device))
    teacher.eval() 

    # 3. Load Student Model (SimpleCNN Distilled)
    print("Loading Student Model (SimpleCNN Distilled)...")
    student = SimpleCNN(num_classes=10).to(device)
    student_path = "best_student_cnn_kd_augmix.pth"
    student.load_state_dict(torch.load(student_path, map_location=device)["model_state_dict"] if "model_state_dict" in torch.load(student_path, map_location=device) else torch.load(student_path, map_location=device))
    student.eval() 

    print("\nStarting Transferability Test (PGD-20, eps=4/255)...")
    print("-" * 50)

    # Trackers for overall and per-class accuracy
    correct_clean_student = [0] * 10
    correct_adv_teacher = [0] * 10
    correct_adv_student = [0] * 10
    total_class = [0] * 10

    for batch_idx, (images, labels) in enumerate(test_loader):
        images, labels = images.to(device), labels.to(device)

        # 1. Baseline: Clean predictions (Student)
        with torch.no_grad():
            clean_preds = student(images).argmax(dim=1)

        # 2. Generate Adversarial Samples (using Teacher)
        adv_images = pgd_attack(teacher, images, labels, device, params["mean"], params["std"], 
                                eps=4/255, alpha=1/255, iters=20, norm="linf")

        # 3. Teacher predictions on adversarial images
        with torch.no_grad():
            adv_teacher_preds = teacher(adv_images).argmax(dim=1)

        # 4. Student predictions on Teacher's adversarial images (Transfer Test)
        with torch.no_grad():
            adv_student_preds = student(adv_images).argmax(dim=1)

        # Update per-class statistics
        for i in range(len(labels)):
            label = labels[i].item()
            total_class[label] += 1
            if clean_preds[i] == label: correct_clean_student[label] += 1
            if adv_teacher_preds[i] == label: correct_adv_teacher[label] += 1
            if adv_student_preds[i] == label: correct_adv_student[label] += 1
        
        if batch_idx % 20 == 0:
            print(f"Processing batch {batch_idx}/{len(test_loader)}...")

    # Calculate final global accuracies
    total_samples = sum(total_class)
    global_clean_student = sum(correct_clean_student) / total_samples
    global_adv_teacher = sum(correct_adv_teacher) / total_samples
    global_adv_student = sum(correct_adv_student) / total_samples

    print("\n" + "=" * 50)
    print("FINAL TRANSFERABILITY RESULTS")
    print("=" * 50)
    print(f"Student Accuracy (on clean samples)        : {global_clean_student*100:.2f}%")
    print(f"Teacher Accuracy (on PGD adversarial samples)  : {global_adv_teacher*100:.2f}%")
    print(f"Student Accuracy (on PGD adversarial samples) (transferability) : {global_adv_student*100:.2f}%")
    print("=" * 50)

    # Save Per-Class Results to CSV
    csv_filename = "adv_transfer_metrics.csv"
    with open(csv_filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Header
        writer.writerow(["Class", "Total_Images", "Clean_Student_Acc(%)", "Adv_Teacher_Acc(%)", "Adv_Student_Transfer_Acc(%)"])
        
        for i in range(10):
            acc_clean = (correct_clean_student[i] / total_class[i]) * 100
            acc_adv_t = (correct_adv_teacher[i] / total_class[i]) * 100
            acc_adv_s = (correct_adv_student[i] / total_class[i]) * 100
            
            writer.writerow([classes[i], total_class[i], f"{acc_clean:.2f}", f"{acc_adv_t:.2f}", f"{acc_adv_s:.2f}"])
            
    print(f"\nDetailed per-class transferability results saved to: {csv_filename}")

if __name__ == "__main__":
    main()