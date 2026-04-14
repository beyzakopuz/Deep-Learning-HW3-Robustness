import copy
import torch
import numpy as np                 # HW3-Task2: Added for AugMix
import random                      # HW3-Task2: Added for AugMix
import torchvision.transforms as T # HW3-Task2: Added for AugMix
import os                          # HW3: Added for saving 
import csv 
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# HW3-Task2: Added augmentations for AugMix

AUGMENTATIONS = [
    T.RandomHorizontalFlip(p=1.0),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    T.RandomGrayscale(p=1.0),
    T.GaussianBlur(kernel_size=3),
]
# HW3-Task2: Added function for AugMix

def augmix(image, preprocess, severity=1, width=3, depth=-1):
    ws = np.float32(np.random.dirichlet([1.0] * width))
    m  = np.float32(np.random.beta(1.0, 1.0))

    base = preprocess(image)
    mix = torch.zeros_like(base)

    for i in range(width):
        image_aug = image.copy() if hasattr(image, "copy") else image

        d = depth if depth > 0 else np.random.randint(1, 4)

        for _ in range(d):
            op = random.choice(AUGMENTATIONS)
            image_aug = op(image_aug)

        mix += ws[i] * preprocess(image_aug)

    x_clean = base
    x_aug   = (1 - m) * x_clean + m * mix

    return x_aug

class AugMixTransform:
    def __init__(self, preprocess):
        self.preprocess = preprocess

    def __call__(self, img):
        x_clean = self.preprocess(img)
        x_aug1  = augmix(img, self.preprocess)
        x_aug2  = augmix(img, self.preprocess)
        return x_clean, x_aug1, x_aug2
    

def get_transforms(params, train=True):
    mean, std = params["mean"], params["std"]

    if params["dataset"] == "mnist":
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:  # cifar10

        # HW3-Task2: Modified for AugMix training
        if train:
            # normal preprocess
            preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            ])

            # AugMix
            if params.get("use_augmix", False):
                    return AugMixTransform(preprocess)
                
            else:
                return transforms.Compose([
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                    ])

        else: # test
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])  

def get_loaders(params):
    train_tf = get_transforms(params, train=True)
    val_tf   = get_transforms(params, train=False)

    if params["dataset"] == "mnist":
        train_ds = datasets.MNIST(params["data_dir"], train=True,  download=True, transform=train_tf)
        val_ds   = datasets.MNIST(params["data_dir"], train=False, download=True, transform=val_tf)
    else:  # cifar10
        train_ds = datasets.CIFAR10(params["data_dir"], train=True,  download=True, transform=train_tf)
        val_ds   = datasets.CIFAR10(params["data_dir"], train=False, download=True, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=params["batch_size"],
                              shuffle=True,  num_workers=params["num_workers"])
    val_loader   = DataLoader(val_ds,   batch_size=params["batch_size"],
                              shuffle=False, num_workers=params["num_workers"])
    return train_loader, val_loader

# HW3-Task2: Edited for AugMix implementation
def train_one_epoch(model, loader, optimizer, criterion, device, log_interval):
    model.train()
    total_loss, correct, n = 0.0, 0, 0

    for batch_idx, (imgs, labels) in enumerate(loader):

        optimizer.zero_grad()

        # AugMix
        if isinstance(imgs, (list, tuple)):
            x_clean, x_aug1, x_aug2 = imgs

            x_clean = x_clean.to(device)
            x_aug1  = x_aug1.to(device)
            x_aug2  = x_aug2.to(device)
            labels  = labels.to(device)

            # forward
            out_clean = model(x_clean)
            out_aug1  = model(x_aug1)
            out_aug2  = model(x_aug2)

            # CE
            loss_ce = criterion(out_clean, labels)

            # probabilities
            p_clean = torch.softmax(out_clean, dim=1)
            p_aug1  = torch.softmax(out_aug1, dim=1)
            p_aug2  = torch.softmax(out_aug2, dim=1)

            # mixture
            p_mixture = (p_clean + p_aug1 + p_aug2) / 3.0
            log_p_mixture = torch.log(torch.clamp(p_mixture, 1e-7, 1))

            # JS divergence
            js = (
                torch.nn.functional.kl_div(log_p_mixture, p_clean, reduction='batchmean') +
                torch.nn.functional.kl_div(log_p_mixture, p_aug1, reduction='batchmean') +
                torch.nn.functional.kl_div(log_p_mixture, p_aug2, reduction='batchmean')
            ) / 3.0

            loss = loss_ce + 12 * js
            preds = out_clean.argmax(1)

        # Baseline
        else:
            imgs, labels = imgs.to(device), labels.to(device)

            out  = model(imgs)
            loss = criterion(out, labels)
            preds = out.argmax(1)

        # backward
        loss.backward()
        optimizer.step()

        total_loss += loss.detach().item() * labels.size(0)
        correct    += preds.eq(labels).sum().item()
        n          += labels.size(0)

        if (batch_idx + 1) % log_interval == 0:
            print(f"  [{batch_idx+1}/{len(loader)}] "
                  f"loss: {total_loss/n:.4f}  acc: {correct/n:.4f}")

    return total_loss / n, correct / n

def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out  = model(imgs)
            loss = criterion(out, labels)
            total_loss += loss.detach().item() * imgs.size(0)
            correct    += out.argmax(1).eq(labels).sum().item()
            n          += imgs.size(0)
    return total_loss / n, correct / n


def run_training(model, params, device):
    print(f"Label smoothing: {params['label_smoothing']}") # HW3-Task2: label smoothing control
    
    # HW3: Added for saving training epochs

    model_name   = params["model"]
    dataset_name = params["dataset"]

    ls_tag = ""
    if params.get("label_smoothing", 0.0) > 0:
        ls_tag = f"ls{params['label_smoothing']}"

    if params.get("use_augmix", False):
        aug_tag = "augmix"
    else:
        aug_tag = "baseline"

    parts = ["training", model_name, dataset_name]

    if ls_tag:
        parts.append(ls_tag)

    parts.append(aug_tag)

    epoch_csv = "_".join(parts) + ".csv"
      
    if not os.path.exists(epoch_csv):
        with open(epoch_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    train_loader, val_loader = get_loaders(params)
    criterion = nn.CrossEntropyLoss(label_smoothing=params["label_smoothing"]) # HW3-Task2: modified
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=params["learning_rate"],
                                 weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_acc     = 0.0
    best_weights = None

    for epoch in range(1, params["epochs"] + 1):
        print(f"\nEpoch {epoch}/{params['epochs']}")
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer,
                                          criterion, device, params["log_interval"])
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"  Train loss: {tr_loss:.4f}  acc: {tr_acc:.4f}")
        print(f"  Val   loss: {val_loss:.4f}  acc: {val_acc:.4f}")


        # HW3: Added to save epoch results
        with open(epoch_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, tr_loss, tr_acc, val_loss, val_acc])

        if val_acc > best_acc:
            best_acc     = val_acc
            best_weights = copy.deepcopy(model.state_dict())
           
            # HW3-Task2: Modified save model part

            ls_tag = ""
            if params.get("label_smoothing", 0.0) > 0:
                ls_tag = f"ls{params['label_smoothing']}"
            
            if params.get("use_augmix", False):
                aug_tag = "augmix"
            else:
                aug_tag = "baseline"

            parts = ["best", model_name, dataset_name]
            if ls_tag:
                parts.append(ls_tag)

            parts.append(aug_tag)

            save_path = "_".join(parts) + ".pth"

            torch.save(best_weights, save_path)

            print(f"  Saved best model → {save_path} (val_acc={best_acc:.4f})")

    if best_weights is not None:
        model.load_state_dict(best_weights)
    print(f"\nTraining done. Best val accuracy: {best_acc:.4f}")


