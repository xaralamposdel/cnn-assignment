import torch
import torch.nn as nn

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        # BLOCK 1
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(64)

        self.bn1_out = nn.BatchNorm2d(64)

        # BLOCK 2
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(128)

        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(128)

        self.bn2_out = nn.BatchNorm2d(128)

        # BLOCK 3
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(256)

        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(256)

        self.bn3_out = nn.BatchNorm2d(256)

        # POOLING
        self.pool = nn.MaxPool2d(2, 2)

        # DROPOUTS
        self.dropout_conv = nn.Dropout(0.2)
        self.dropout_fc = nn.Dropout(0.3)   # UPDATED (was 0.5)

        # FULLY CONNECTED
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)

        self.fc2 = nn.Linear(512, 10)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        # BLOCK 1
        x = self.relu(self.bn1_1(self.conv1(x)))
        x = self.relu(self.bn1_2(self.conv2(x)))
        x = self.bn1_out(self.pool(x))  # 32 → 16

        # BLOCK 2
        x = self.relu(self.bn2_1(self.conv3(x)))
        x = self.relu(self.bn2_2(self.conv4(x)))
        x = self.bn2_out(self.pool(x))  # 16 → 8
        x = self.dropout_conv(x)

        # BLOCK 3
        x = self.relu(self.bn3_1(self.conv5(x)))
        x = self.relu(self.bn3_2(self.conv6(x)))
        x = self.bn3_out(self.pool(x))  # 8 → 4
        x = self.dropout_conv(x)

        # FULLY CONNECTED
        x = torch.flatten(x, 1)
        x = self.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout_fc(x)
        x = self.fc2(x)

        return x

net = Net()
