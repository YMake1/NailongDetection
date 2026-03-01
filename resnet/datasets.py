import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset, random_split
from torchvision import transforms

class DataSets(Dataset):
    def __init__(self, root_dir, phase='train', transform=None, sobel=False):
        if phase not in ['train', 'test']:
            raise ValueError('phase must be train or test')
        self.root_dir = root_dir
        self.phase = phase
        self.transform = transform
        self.sobel = sobel
        self.image_paths = []
        self.labels = []
        self.target_folder = 'nailong'
        self.other_folder = 'other'
        phase_dir = os.path.join(self.root_dir, self.phase)
        target_dir = os.path.join(phase_dir, self.target_folder)
        other_dir = os.path.join(phase_dir, self.other_folder)
        for filename in os.listdir(target_dir):
            img_path = os.path.join(target_dir, filename)
            self.image_paths.append(img_path)
            self.labels.append(1)
        for filename in os.listdir(other_dir):
            img_path = os.path.join(other_dir, filename)
            self.image_paths.append(img_path)
            self.labels.append(0)

    def __len__(self):
        return len(self.image_paths)

    def _compute_sobel(self, img):
        img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        grad_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        return magnitude.astype(np.uint8)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path)
        if img.mode == 'P' and 'transparency' in img.info:
            img = img.convert('RGBA')
            img = img.convert('RGB')
        else:
            img = img.convert('RGB')
        if self.sobel:
            img_np = np.array(img)
            sobel_channel = self._compute_sobel(img_np)
            sobel_channel = np.expand_dims(sobel_channel, axis=-1)
            img_with_sobel = np.concatenate((img_np, sobel_channel), axis=-1)
            img = Image.fromarray(img_with_sobel)
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

def split_train_val(train_dataset, val_size_ratio=0.2):
    val_size = int(len(train_dataset) * val_size_ratio)
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = random_split(train_dataset, [train_size, val_size])
    return train_subset, val_subset

class CustomTransforms:
    class Normalize(transforms.Normalize):
        def __init__(self, mean, std):
            super().__init__(mean, std)
        def forward(self, tensor):
            if tensor.shape[0] == 4:
                tensor_rgb = tensor[:3]
                tensor_rgb = super().forward(tensor_rgb)
                tensor_alpha = tensor[3]
                tensor_alpha = tensor_alpha.unsqueeze(0)
                return torch.cat((tensor_rgb, tensor_alpha), dim=0)
            else:
                return super().forward(tensor)

    class ColorJitter(transforms.ColorJitter):
        def __init__(self, brightness=0, contrast=0, saturation=0, hue=0):
            super().__init__(brightness, contrast, saturation, hue)
        def forward(self, img):
            img_np = np.array(img)
            if img_np.shape[2] == 4:
                rgb = img_np[:, :, :3]
                sobel = img_np[:, :, 3]
                rgb_img = Image.fromarray(rgb)
                rgb_img = super().forward(rgb_img)
                rgb_np = np.array(rgb_img)
                sobel = np.expand_dims(sobel, axis=-1)
                combined = np.concatenate((rgb_np, sobel), axis=-1)
                img = Image.fromarray(combined.astype('uint8'))
            else:
                img = super().forward(img)
            return img

transform = transforms.Compose([
    # transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.RandomResizedCrop(size=(224, 224), scale=(0.9, 1.0)),
    CustomTransforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    # transforms.RandomGrayscale(p=0.2),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    CustomTransforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    CustomTransforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

if __name__ == '__main__':
    train_dataset = DataSets(root_dir='./data/src', phase='train', transform=transform, sobel=True)
    test_dataset = DataSets(root_dir='./data/src', phase='test', transform=transform, sobel=False)

    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    for images, labels in train_loader:
        print(f"Batch shape: {images.shape}")
        print(f"Labels: {labels}")
        img = images[0]
        img_np = img.numpy()
        num_channels = img_np.shape[0]
        print(f"Number of channels: {num_channels}")
        fig, axs = plt.subplots(1, num_channels, figsize=(15, 5))
        for i in range(num_channels):
            channel_data = img_np[i]
            axs[i].imshow(channel_data, cmap='gray')
            axs[i].set_title(f"Channel {i+1}")
            axs[i].axis('off')
        plt.show()
        break
