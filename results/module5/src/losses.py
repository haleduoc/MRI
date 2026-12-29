
import torch
import torch.nn as nn


class BCEDiceLoss(nn.Module):

    def __init__(
        self,
        bce_weight=1.0,
        dice_weight=1.0,
        smooth=1e-6
    ):

        super().__init__()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

        self.bce = nn.BCEWithLogitsLoss()

    def components(self, logits, targets):

        logits = logits.float()
        targets = targets.float()

        bce_loss = self.bce(
            logits, targets
        )

        probabilities = torch.sigmoid(
            logits
        )

        probabilities = probabilities.flatten(1)
        targets = targets.flatten(1)

        intersection = (
            probabilities * targets
        ).sum(dim=1)

        denominator = (
            probabilities.sum(dim=1)
            + targets.sum(dim=1)
        )

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        dice_loss = 1.0 - dice.mean()

        return bce_loss, dice_loss

    def forward(self, logits, targets):

        bce_loss, dice_loss = self.components(
            logits, targets
        )

        total_loss = (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )

        return total_loss
