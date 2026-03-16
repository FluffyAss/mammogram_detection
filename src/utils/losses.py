import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        """
        pred: tensor of shape (B, C, H, W) -> logits
        target: tensor of shape (B, C, H, W) -> binary mask (0 or 1)
        """
        # Apply sigmoid to convert logits to probabilities
        pred = torch.sigmoid(pred)
        
        # Flatten
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        
        loss = 1 - ((2. * intersection + self.smooth) /
                    (pred_flat.sum() + target_flat.sum() + self.smooth))
        
        return loss

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2, smooth=1e-6):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, inputs, targets):
        # Inputs: Logits
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * bce_loss
        return focal_loss.mean()

class BCEDiceLoss(nn.Module):
    def __init__(self, alpha=0.5, pos_weight=None):
        super(BCEDiceLoss, self).__init__()
        self.alpha = alpha
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice = DiceLoss()

    def forward(self, pred, target):
        loss = self.alpha * self.bce(pred, target) + (1 - self.alpha) * self.dice(pred, target)
        return loss

class FocalDiceLoss(nn.Module):
    """
    Combination of Focal Loss (focus on hard examples) and Dice Loss (focus on overlap).
    Good for class imbalance and small lesions.
    """
    def __init__(self, alpha=0.5, gamma=2.0):
        super(FocalDiceLoss, self).__init__()
        self.alpha = alpha
        self.focal = FocalLoss(gamma=gamma, alpha=0.25) # alpha in focal is balance class param
        self.dice = DiceLoss()

    def forward(self, pred, target):
        # pred is logits
        focal = self.focal(pred, target)
        dice = self.dice(pred, target)
        return self.alpha * focal + (1 - self.alpha) * dice
