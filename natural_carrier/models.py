"""Fresh classifiers for 32x32 RGB tensors. No weight downloads."""
from torch import nn
from torchvision import models


def make(name, classes):
    """Use the CIFAR ResNet stem and the standard DenseNet-121 stem."""
    if classes not in (10, 100):
        raise ValueError("expected 10 or 100 output classes")
    if name == "densenet121":
        return models.densenet121(weights=None, num_classes=classes)
    if name == "resnet18":
        net = models.resnet18(weights=None, num_classes=classes)
    elif name == "resnet34":
        net = models.resnet34(weights=None)
        net.fc = nn.Linear(net.fc.in_features, classes)
    else:
        raise ValueError("unknown architecture; use --factory for custom models")
    net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net
