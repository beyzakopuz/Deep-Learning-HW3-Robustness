import torch
import os # HW3: Added this to save test results
import csv # HW3: Added this to save test results
import numpy as np # HW3-Task1: Added to load CIFAR-10-C
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from train import get_transforms
from attacks import pgd_attack # HW3-Task3: Added for PGD

@torch.no_grad()
def run_test(model, params, device):
    tf = get_transforms(params, train=False)

    # model.load_state_dict(torch.load(params["save_path"], map_location=device)) # HW3-Task1: modified to add the option for running previous models.
    if params["checkpoint_path"] is not None:
        print("Loading model from checkpoint_path...")
        state_dict = torch.load(params["checkpoint_path"], map_location=device)
    else:
        print("Loading model from save_path...")
        state_dict = torch.load(params["save_path"], map_location=device)

    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        model.load_state_dict(state_dict["model_state_dict"])
    else:
        model.load_state_dict(state_dict)
    
    model.eval()

    # ================= CSV SETUP ================= # HW3: Added to save results
    csv_file = "results.csv"
    if not os.path.exists(csv_file):
        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "checkpoint", "dataset", "corruption", "class", "accuracy"])

    model_name = params["model"]

    if params["checkpoint_path"] is not None:
        checkpoint_name = os.path.basename(params["checkpoint_path"]).replace(".pth", "")
    else:
        checkpoint_name = "scratch"

    dataset_name = params["dataset"]


    if params["dataset"] == "mnist":
        test_ds = datasets.MNIST(params["data_dir"], train=False, download=True, transform=tf)

    elif params["dataset"] == "cifar10":
        test_ds = datasets.CIFAR10(params["data_dir"], train=False, download=True, transform=tf)

    # HW3-Task1: Added to load CIFAR-10-C and test robustness against all corruption types
    elif params["dataset"] == "cifar10c":

        # Corruptions in the CIFAR-10-C folder
        corruptions = [
            "gaussian_noise", "shot_noise", "impulse_noise",
            "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
            "snow", "frost", "fog",
            "brightness", "contrast",
            "elastic_transform", "pixelate", "jpeg_compression"
        ]

        # Load all possible corrupted data
        for corruption in corruptions:
            print(f"\n--- Testing corruption: {corruption} ---")

            data = np.load(f"CIFAR-10-C/{corruption}.npy")
            labels = np.load("CIFAR-10-C/labels.npy")

            # severity = 1
            data = data[:10000]
            labels = labels[:10000]

            data = torch.tensor(data).permute(0, 3, 1, 2).float() / 255.0
            labels = torch.tensor(labels)

            # normalize
            mean = torch.tensor(params["mean"]).view(1, 3, 1, 1)
            std  = torch.tensor(params["std"]).view(1, 3, 1, 1)
            data = (data - mean) / std

            test_ds = torch.utils.data.TensorDataset(data, labels)

            loader = DataLoader(test_ds, batch_size=params["batch_size"],
                                shuffle=False, num_workers=params["num_workers"])

            correct, n = 0, 0

            class_correct = [0] * params["num_classes"]
            class_total   = [0] * params["num_classes"]

            for imgs, labels in loader:
                imgs, labels = imgs.to(device), labels.to(device)

                # ===== PGD (OPTIONAL) ===== # HW3-Task3: PGD
                attack_type = params.get("attack", "none")
                if attack_type in ["pgd_linf", "pgd_l2"]:
                    with torch.enable_grad():
                        if attack_type == "pgd_linf":
                            imgs = pgd_attack(
                                model, imgs, labels, device, 
                                mean=params["mean"], std=params["std"],
                                eps=4/255, alpha=1/255, iters=20, norm="linf"
                            )
                        elif attack_type == "pgd_l2":
                            imgs = pgd_attack(
                                model, imgs, labels, device,
                                mean=params["mean"], std=params["std"],
                                eps=0.25, alpha=0.05, iters=20, norm="l2"
                            )
                
                # ===== EVALUATION =====
                preds = model(imgs).argmax(1)

                correct += preds.eq(labels).sum().item()
                n       += imgs.size(0)

                for p, t in zip(preds, labels):
                    class_correct[t] += (p == t).item()
                    class_total[t]   += 1

            acc = correct / n
            print(f"{corruption} accuracy: {acc:.4f}")

            # HW3: Save as CSV
            # overall accuracy
            with open(csv_file, "a", newline="") as f:
                writer = csv.writer(f)
                attack_name = params.get("attack", "none")
                writer.writerow([model_name, checkpoint_name, dataset_name, f"{corruption}_{attack_name}", "overall", acc])

            # per-class accuracy
            for i in range(params["num_classes"]):
                class_acc = class_correct[i] / class_total[i]
                with open(csv_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    attack_name = params.get("attack", "none")
                    writer.writerow([model_name, checkpoint_name, dataset_name, f"{corruption}_{attack_name}", i, class_acc])
        return

    loader = DataLoader(test_ds, batch_size=params["batch_size"],
                        shuffle=False, num_workers=params["num_workers"])


    correct, n = 0, 0
    class_correct = [0] * params["num_classes"]
    class_total   = [0] * params["num_classes"]

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        # ===== PGD (OPTIONAL) ===== # HW3-Task3: PGD
        attack_type = params.get("attack", "none")
        if attack_type in ["pgd_linf", "pgd_l2"]:
            with torch.enable_grad():
                if attack_type == "pgd_linf":
                    imgs = pgd_attack(
                        model, imgs, labels, device,
                        mean=params["mean"], std=params["std"],
                        eps=4/255, alpha=1/255, iters=20, norm="linf"
                    )
                elif attack_type == "pgd_l2":
                    imgs = pgd_attack(
                        model, imgs, labels, device,
                        mean=params["mean"], std=params["std"],
                        eps=0.25, alpha=0.05, iters=20, norm="l2"
                    )

        # ===== EVALUATION =====
        preds = model(imgs).argmax(1)

        correct += preds.eq(labels).sum().item()
        n       += imgs.size(0)

        for p, t in zip(preds, labels):
            class_correct[t] += (p == t).item()
            class_total[t]   += 1

    print(f"\n=== Test Results ===")
    print(f"Overall accuracy: {correct/n:.4f}  ({correct}/{n})\n")
    for i in range(params["num_classes"]):
        acc = class_correct[i] / class_total[i]
        print(f"  Class {i}: {acc:.4f}  ({class_correct[i]}/{class_total[i]})")


    # HW3: Adding this to save test results
    # overall
    with open(csv_file, "a", newline="") as f:
        writer = csv.writer(f)
        attack_name = params.get("attack", "none")
        writer.writerow([model_name, checkpoint_name, dataset_name, attack_name, "overall", correct/n])

    # per-class
    for i in range(params["num_classes"]):
        acc = class_correct[i] / class_total[i]
        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            attack_name = params.get("attack", "none")
            writer.writerow([model_name, checkpoint_name, dataset_name, attack_name, i, acc])