import torch
from PIL import Image
import os

from resnet.datasets import DataSets, test_transform
from train import BATCH_SIZE, MODEL_PATH, DATA_ROOT, SOBEL, model, device
from resnet.logger import set_logger

def evaluate_model(model, test_loader, device):
    model.eval()
    correct_target = 0
    correct_other = 0
    total_target = 0
    total_other = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            target_mask = labels == 1
            other_mask = labels == 0
            correct_target += (predicted[target_mask] == labels[target_mask]).sum().item()
            correct_other += (predicted[other_mask] == labels[other_mask]).sum().item()
            total_target += target_mask.sum().item()
            total_other += other_mask.sum().item()
    accuracy_target = 100 * correct_target / total_target if total_target > 0 else 0
    accuracy_other = 100 * correct_other / total_other if total_other > 0 else 0
    logger.info(f"Target accuracy: {accuracy_target:.2f}%")
    logger.info(f"Other accuracy: {accuracy_other:.2f}%")
    return accuracy_target, accuracy_other

def predict_images_in_folder(folder_path, model, device):
    model.eval()
    predictions = {}
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image = Image.open(file_path).convert('RGB')
            image = test_transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                output = model(image)
                _, predicted_class = torch.max(output, 1)
            predictions[filename] = predicted_class.item()
    return predictions

def predict_single_image(image_path, model, device):
    model.eval()
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"The image at {image_path} does not exist.")
    image = Image.open(image_path).convert('RGB')
    image = test_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        _, predicted_class = torch.max(output, 1)
    return predicted_class.item()

if __name__ == '__main__':
    logger = set_logger('./logs/logs/predict.log')
    # device = torch.device(DEVICE)
    # model = ResNet50(num_classes=2, pretrained_model_path=MODEL_PATH).to(device)
    
    test_dataset = DataSets(root_dir=DATA_ROOT, phase='test', transform=test_transform, sobel=SOBEL)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # print(predict_single_image("./data/src/test/nailong/10001.png", model, device))
    # print(predict_images_in_folder("./data/src/test/other", model, device))

    logger.info(f"Evaluating model {MODEL_PATH}")
    evaluate_model(model, test_loader, device)
