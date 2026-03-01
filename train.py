import torch
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
import adabound
from torch.utils.tensorboard import SummaryWriter
from collections import OrderedDict, Counter
import time, os
from typing import Union

from resnet.models import ResNet50, ResNeSt50, ResNet50SE
from resnet.datasets import DataSets, split_train_val, transform
from resnet.logger import set_logger
from config import Config

MODEL = 'resnet50se'
model_config = Config().get_model_config(MODEL)
BATCH_SIZE = model_config['batch_size']
EPOCHS = model_config['epochs']
LR = model_config['learning_rate']
SOBEL = model_config['sobel']
ACCUMULATION_STEPS = model_config['accumulation_steps']
MODELS_ROOT = './logs/models'
MODEL_PATH = f'{MODELS_ROOT}/{MODEL}/{MODEL}.pth'
CHECKPOINT_PATH = f'{MODELS_ROOT}/{MODEL}/{MODEL}_checkpoint.pth'
DATA_ROOT = './data/src'
DEVICE = 'cuda'

device = torch.device(DEVICE)
model : Union[ResNeSt50, ResNet50, ResNet50SE]
if MODEL == 'resnest50':
    model = ResNeSt50(num_classes=2, pretrained_model_path=MODEL_PATH).to(device)
elif MODEL == 'resnet50':
    model = ResNet50(num_classes=2, pretrained_model_path=MODEL_PATH).to(device)
elif MODEL == 'resnet50se':
    model = ResNet50SE(num_classes=2, pretrained_model_path=MODEL_PATH).to(device)

def no_prefix(state_dict, prefix='model.'):
    """
    Remove the prefix from the keys in the state_dict.
    :param `state_dict`: The state_dict to be modified.
    :param `prefix`: The prefix to be removed.
    :return: The modified state_dict.
    """
    if prefix == '':
        return state_dict
    new_state_dict = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith(prefix):
            new_key = key[len(prefix):]
        else:
            new_key = key
        new_state_dict[new_key] = value
    return new_state_dict

def need_prefix(state_dict, prefix='model.'):
    """
    Add the prefix to the keys in the state_dict.
    :param `state_dict`: The state_dict to be modified.
    :param `prefix`: The prefix to be added.
    :return: The modified state_dict.
    """
    if prefix == '':
        return state_dict
    new_state_dict = OrderedDict()
    for key, value in state_dict.items():
        if not key.startswith(prefix):
            new_key = prefix + key
        new_state_dict[new_key] = value
    return new_state_dict

def save_checkpoint(epoch, model, optimizer, loss, checkpoint_path):
    """
    Save the model checkpoint.
    :param `epoch`: The current epoch.
    :param `model`: The model to be saved.
    :param `optimizer`: The optimizer to be saved.
    :param `loss`: The loss to be saved.
    :param `checkpoint_path`: The path to save the checkpoint.
    """
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': no_prefix(model.state_dict()),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Checkpoint saved to {checkpoint_path}")

def load_checkpoint(checkpoint_path, model, optimizer):
    """
    Load the model checkpoint.
    :param `checkpoint_path`: The path to load the checkpoint.
    :param `model`: The model to be loaded.
    :param `optimizer`: The optimizer to be loaded.
    :return: The loaded model, optimizer, epoch, and loss.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(need_prefix(checkpoint['model_state_dict']), strict=False)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    logger.info(f"Checkpoint loaded from {checkpoint_path}. Starting from epoch {epoch}.")
    return model, optimizer, epoch, loss

def evaluate_on_validation(model, val_loader, criterion):
    """
    Evaluate the model on the validation set.
    :param `model`: The model to be evaluated.
    :param `val_loader`: The validation data loader.
    :param `criterion`: The loss function.
    :return: The validation loss and accuracy.
    """
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    val_loss /= len(val_loader)
    val_acc = 100 * correct / total
    return val_loss, val_acc

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.01):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = None
        self.counter = 0
        self.early_stop = False
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def start_training(
    model, train_loader, val_loader, criterion, optimizer, num_epochs,
    checkpoint_path, final_model_path, writer: SummaryWriter, accumulation_steps=1
):
    scaler = torch.amp.GradScaler(DEVICE)
    if checkpoint_path and os.path.exists(checkpoint_path):
        model, optimizer, start_epoch, last_loss = load_checkpoint(checkpoint_path, model, optimizer)
    else:
        logger.info("No checkpoint found. Starting from scratch.")
        start_epoch = 0
        last_loss = None
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5, min_lr=1e-6)
    early_stopping = EarlyStopping(patience=5, min_delta=0.01)
    if writer and start_epoch == 0:
        writer.add_graph(model, next(iter(train_loader))[0].to(device))
    logger.info("Model has been added to TensorBoard")
    for epoch in range(start_epoch, num_epochs):
        logger.info(f"Epoch [{epoch+1}/{num_epochs}] training...")
        for idx, param_group in enumerate(optimizer.param_groups):
            current_lr = param_group['lr']
            if writer:
                writer.add_scalar(f'Learning_Rate/Group_{idx}', current_lr, epoch)
        running_loss = 0.0
        correct = 0
        total = 0
        start_time = time.time()
        model.train()
        if writer:
            for name, param in model.named_parameters():
                writer.add_histogram(f'weights/{name}', param, epoch)
        accumulation_count = 0
        optimizer.zero_grad()
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            with torch.amp.autocast(DEVICE):
                outputs = model(inputs)
                loss = criterion(outputs, labels) / accumulation_steps
            scaler.scale(loss).backward()
            accumulation_count += 1
            if accumulation_count == accumulation_steps:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                accumulation_count = 0
            running_loss += loss.item() * accumulation_steps
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        if accumulation_count > 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        epoch_time = time.time() - start_time
        logger.info(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%, Time: {epoch_time:.2f}s")
        if writer:
            writer.add_scalar('Training/Loss', epoch_loss, epoch)
            writer.add_scalar('Training/Accuracy', epoch_acc, epoch)
        save_checkpoint(epoch + 1, model, optimizer, epoch_loss, checkpoint_path)
        logger.info(f"Epoch {epoch+1} finished! Saving model weights to {final_model_path}...")
        new_state_dict = no_prefix(model.state_dict())
        torch.save(new_state_dict, final_model_path)
        val_loss, val_acc = evaluate_on_validation(model, val_loader, criterion)
        logger.info(f"Epoch {epoch+1} validation - Loss: {val_loss:.4f}, Accuracy: {val_acc:.2f}%")
        if writer:
            writer.add_scalar('Validation/Loss', val_loss, epoch)
            writer.add_scalar('Validation/Accuracy', val_acc, epoch)
        scheduler.step(val_loss)
        early_stopping(val_loss)
        # if early_stopping.early_stop:
        #     logger.info("Early stopping triggered. Stopping training...")
        #     break
    logger.info(f"Final model saved to {final_model_path}")

def get_optimizer(optimizer_name, model_parameters, lr, **kwargs):
    optimizers = {
        'AdamW': optim.AdamW,
        'Adam': optim.Adam,
        'SGD': optim.SGD,
        'RMSprop': optim.RMSprop,
        'Adagrad': optim.Adagrad,
        'AdaBound': adabound.AdaBound,
    }
    if optimizer_name not in optimizers:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    return optimizers[optimizer_name](model_parameters, lr=lr, **kwargs)

if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise Exception("CUDA is not available. Please check your GPU settings and environment.")

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = get_optimizer('AdaBound', model.parameters(), lr=LR)

    print("Data loading...")
    st = time.time()
    train_dataset = DataSets(root_dir=DATA_ROOT, phase='train', transform=transform, sobel=SOBEL)
    train_subset, val_subset = split_train_val(train_dataset, val_size_ratio=0.03)
    train_labels = [train_dataset[i][1] for i in train_subset.indices]
    label_counts = Counter(train_labels)
    total_count = len(train_subset)
    class_weights = {cls: (total_count / count) / len(label_counts) for cls, count in label_counts.items()}
    sample_weights = [class_weights[label] for label in train_labels]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    # train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, num_workers=4, sampler=sampler)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, num_workers=4, shuffle=False)
    print(f"Data loading took {time.time() - st:.4f}s")

    logger = set_logger(log_file='./logs/logs/training.log')
    writer = SummaryWriter(log_dir=f'./logs/tensorboard/{type(model).__name__}')

    logger.info(
        "Training model with dataset sizes - Training: %s, Validation: %s; "
        "Device: %s; Memory: %sMB; Batch size: %s; Accumulation steps: %s; Epochs: %s; Model: %s; Checkpoint: %s; Data root: %s.",
        len(train_subset),
        len(val_subset),
        torch.cuda.get_device_name(),
        torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1024 ** 2,
        BATCH_SIZE,
        ACCUMULATION_STEPS,
        EPOCHS,
        MODEL_PATH,
        CHECKPOINT_PATH,
        DATA_ROOT
    )
    start_training(
        model, train_loader, val_loader, criterion, optimizer,
        EPOCHS, CHECKPOINT_PATH, MODEL_PATH, writer, ACCUMULATION_STEPS
    )
    logger.info("Training finished!")
    writer.close()
