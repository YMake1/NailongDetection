import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from resnest.torch import resnest50
from collections import OrderedDict

def _check(state_dict, num_classes, prefix=''):
    """
    Check a state_dict if it's produced by a model that has the same
    :param `state_dict`: the state_dict to be checked.
    :param `num_classes`: the number of classes to be checked in fc.
    :param `prefix`: the prefix that the state_dict must have.
    :return: the corrected state_dict.
    """
    corrected_state_dict = OrderedDict()
    for k, v in state_dict.items():
        if not k.startswith(prefix):
            k = prefix + k
        corrected_state_dict[k] = v
    if f'{prefix}fc.weight' in corrected_state_dict:
        fc_weight = corrected_state_dict[f'{prefix}fc.weight']
        if fc_weight.size(0) != num_classes:
            print(f'WARNING: num_classes mismatch fc : {num_classes} vs {fc_weight.size(0)}  CHANGED')
            corrected_state_dict[f'{prefix}fc.weight'] = torch.randn(num_classes, fc_weight.size(1))
            corrected_state_dict[f'{prefix}fc.bias'] = torch.zeros(num_classes)
    return corrected_state_dict

class ResNet50(nn.Module):
    def __init__(self, num_classes=2, pretrained_model_path=None, dropout_rate=0.2):
        super().__init__()
        if pretrained_model_path:
            try:
                state_dict = torch.load(pretrained_model_path, weights_only=True)
                state_dict = _check(state_dict, num_classes, prefix='')
                self.model = resnet50(weights=None, num_classes=num_classes)
                self.model.load_state_dict(state_dict)
            except Exception as e:
                raise NotImplementedError(e, '\nmodel is not found or suitable, please download from https://download.pytorch.org/models/resnet50-19c8e357.pth or use a correct model')
        else:
            # self.model = resnet50(weights=ResNet50_Weights.DEFAULT)
            raise NotImplementedError("Pretrained ResNet50 model not available!\nPlease download from https://download.pytorch.org/models/resnet50-19c8e357.pth")
        self.dropout = nn.Dropout(p=dropout_rate)
    def forward(self, x):
        x = self.model(x)
        x = self.dropout(x)
        return x

class ResNeSt50(nn.Module):
    def __init__(self, num_classes=2, pretrained_model_path=None, dropout_rate=0.2):
        super().__init__()
        if pretrained_model_path:
            try:
                state_dict = torch.load(pretrained_model_path, weights_only=True)
                state_dict = _check(state_dict, num_classes, prefix='')
                self.model = resnest50(pretrained=False, num_classes=num_classes)
                self.model.load_state_dict(state_dict, strict=False)
            except Exception as e:
                raise NotImplementedError(e, '\nmodel is not found or suitable, please download from https://github.com/zhanghang1989/ResNeSt/releases/download/weights_step1/resnest50-528c19ca.pth or use a correct model')
        else:
            # self.model = resnest50(pretrained=True, num_classes=num_classes)
            raise NotImplementedError("Pretrained ResNeSt50 model not available!\nPlease download from https://github.com/zhanghang1989/ResNeSt/releases/download/weights_step1/resnest50-528c19ca.pth")
        self.dropout = nn.Dropout(p=dropout_rate)
    def forward(self, x):
        x = self.model(x)
        x = self.dropout(x)
        return x

class SEBottleneck(nn.Module):
    class SEBlock(nn.Module):
        def __init__(self, in_channels, reduction=16):
            super().__init__()
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Linear(in_channels, in_channels // reduction)
            self.fc2 = nn.Linear(in_channels // reduction, in_channels)
            self.sigmoid = nn.Sigmoid()
        def forward(self, x):
            batch_size, channels, _, _ = x.size()
            y = self.avg_pool(x).view(batch_size, channels)
            y = F.relu(self.fc1(y))
            y = self.fc2(y)
            y = self.sigmoid(y).view(batch_size, channels, 1, 1)
            return x * y
    def __init__(self, bottleneck, in_channels, reduction=16):
        super().__init__()
        self.bottleneck = bottleneck
        self.se_block = self.SEBlock(in_channels, reduction)
    def forward(self, x):
        x = self.bottleneck(x)
        x = self.se_block(x)
        return x

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel_size must be 3 or 7"
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)

class MyLayer(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()
        self.kernel = self.create_circular_kernel(kernel_size=5)
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2, groups=in_channels, bias=False)
        self.conv.weight.data = self.kernel
        self.spatial_attention = SpatialAttention(kernel_size=7)
    def create_circular_kernel(self, kernel_size=5):
        center = kernel_size // 2
        kernel = torch.zeros((kernel_size, kernel_size))
        for i in range(kernel_size):
            for j in range(kernel_size):
                dist = torch.sqrt(torch.tensor((i - center) ** 2 + (j - center) ** 2).float())
                if dist <= center:
                    kernel[i, j] = 1
                else:
                    kernel[i, j] = 0
        kernel = kernel / kernel.sum()
        kernel = kernel.unsqueeze(0).unsqueeze(0)
        return kernel.expand(4, 1, kernel_size, kernel_size)
    def forward(self, x):
        edge_features = self.conv(x)
        attention_weights = self.spatial_attention(edge_features)
        return edge_features * attention_weights

class ResNet50SE(nn.Module):
    def __init__(self, num_classes=2, pretrained_model_path=None, dropout_rate=0.4):
        super().__init__()
        self.model = resnet50(weights=None, num_classes=num_classes)
        self.model.layer1[0] = SEBottleneck(self.model.layer1[0], 256)
        self.model.layer1[1] = SEBottleneck(self.model.layer1[1], 256)
        self.model.layer1[2] = SEBottleneck(self.model.layer1[2], 256)
        self.model.layer2[0] = SEBottleneck(self.model.layer2[0], 512)
        self.model.layer2[1] = SEBottleneck(self.model.layer2[1], 512)
        self.model.layer2[2] = SEBottleneck(self.model.layer2[2], 512)
        self.model.layer2[3] = SEBottleneck(self.model.layer2[3], 512)
        self.model.layer3[0] = SEBottleneck(self.model.layer3[0], 1024)
        self.model.layer3[1] = SEBottleneck(self.model.layer3[1], 1024)
        self.model.layer3[2] = SEBottleneck(self.model.layer3[2], 1024)
        self.model.layer3[3] = SEBottleneck(self.model.layer3[3], 1024)
        self.model.layer4[0] = SEBottleneck(self.model.layer4[0], 2048)
        self.model.layer4[1] = SEBottleneck(self.model.layer4[1], 2048)
        self.model.layer4[2] = SEBottleneck(self.model.layer4[2], 2048)
        self.model.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained_model_path:
            try:
                state_dict = torch.load(pretrained_model_path, weights_only=True)
                state_dict = _check(state_dict, num_classes, prefix='')
                conv1_weight = state_dict['conv1.weight']
                if conv1_weight.shape[1] == 3:
                    avg_channel = conv1_weight.mean(dim=1, keepdim=True)
                    conv1_weight = torch.cat([conv1_weight, avg_channel], dim=1)
                    state_dict['conv1.weight'] = conv1_weight
                self.model.load_state_dict(state_dict, strict=False)
            except Exception as e:
                raise NotImplementedError('model is not found or suitable, please set the pretrained_model_path to `None` in train.py or use a correct model')
        else:
            print("WARNING: no pretrained model is used, weights are randomly initialized")
            pass
        self.mylayer = MyLayer(in_channels=4)
        self.dropout = nn.Dropout(p=dropout_rate)
    def forward(self, x):
        # x = self.model(x)
        x = self.mylayer(x)
        x = self.model.conv1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.model.fc(x)
        x = self.dropout(x)
        return x

if __name__ == '__main__':
    model_resnet50 = ResNet50(pretrained_model_path='./logs/models/resnet50/resnet50.pth')
    print("ResNet50:\n", model_resnet50)
    model_resnest50 = ResNeSt50(pretrained_model_path='./logs/models/resnest50/resnest50.pth')
    print("ResNeSt50:\n", model_resnest50)
    model_resnet50se = ResNet50SE(pretrained_model_path='./logs/models/resnet50se/resnet50se.pth')
    print("ResNet50SE:\n", model_resnet50se)
