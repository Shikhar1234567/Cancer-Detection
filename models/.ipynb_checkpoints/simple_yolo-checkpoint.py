import torch.nn as nn

class SimpleYOLO(nn.Module):
    def __init__(self):
        super(SimpleYOLO, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1),  # 112x112
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),  # 56x56
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),  # 28x28
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),  # 14x14
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # 1x1
        )
        self.fc = nn.Linear(128, 5)  # [class, x1, y1, x2, y2]

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
