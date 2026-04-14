 # HW3-Task3: Attack file for PDG attack.

import torch
import torch.nn.functional as F

def pgd_attack(model, images, labels, device, mean, std, eps=4/255, alpha=1/255, iters=20, norm="linf"):
    """
    Generate adversarial examples using PGD with L_inf or L_2 norm.
    """
    images = images.to(device)
    labels = labels.to(device)
    
    mean_t = torch.tensor(mean).view(1, 3, 1, 1).to(device)
    std_t = torch.tensor(std).view(1, 3, 1, 1).to(device)
    
    # Denormalize the images to [0, 1]
    images_denorm = images * std_t + mean_t
    
    adv_images = images_denorm.clone().detach()
    adv_images.requires_grad = True
    
    for _ in range(iters):
        adv_images.requires_grad = True
        
        # Normalize the images again
        adv_images_norm = (adv_images - mean_t) / std_t
        outputs = model(adv_images_norm)
        
        loss = F.cross_entropy(outputs, labels)
        
        if adv_images.grad is not None:
            adv_images.grad.zero_()
            
        loss.backward()
        
        with torch.no_grad():
            if norm.lower() == "linf":
                # L_infinity Norm Attack
                adv_images = adv_images + alpha * adv_images.grad.sign()
                eta = torch.clamp(adv_images - images_denorm, min=-eps, max=eps)
                adv_images = torch.clamp(images_denorm + eta, min=0.0, max=1.0)
                
            elif norm.lower() == "l2":
                # L_2 Norm Attack
                grad = adv_images.grad
                grad_norms = torch.norm(grad.view(grad.shape[0], -1), p=2, dim=1) + 1e-10
                grad_norms = grad_norms.view(-1, 1, 1, 1)
                
                adv_images = adv_images + alpha * (grad / grad_norms)
                eta = adv_images - images_denorm
                
                eta_norms = torch.norm(eta.view(eta.shape[0], -1), p=2, dim=1)
                eta_norms = eta_norms.view(-1, 1, 1, 1)
                
                factor = torch.min(torch.tensor(1.0).to(device), eps / eta_norms)
                eta = eta * factor
                
                adv_images = torch.clamp(images_denorm + eta, min=0.0, max=1.0)

    return (adv_images - mean_t) / std_t