import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import SimpleCNN
from logger_config import setup_logger

# ========== 固定配置（写死在代码中）==========
DATA_ROOT = "./data/"               # 存放 MNIST 的根目录
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RANDOM_SEED = 42
LOG_FILE = 'training_v0.1.log'
# ============================================

def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    # 初始化日志
    logger = setup_logger(LOG_FILE)
    logger.info(f"Using device: {DEVICE}")
    logger.info(f"Hyperparameters: BatchSize={BATCH_SIZE}, Epochs={EPOCHS}, LR={LEARNING_RATE}")

    # 固定随机种子
    set_seed(RANDOM_SEED)

    # 数据预处理（仅基本变换，无数据增强）
    transform = transforms.Compose([
        transforms.ToTensor(),               # 转为Tensor并缩放到[0,1]
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST 均值和标准差
    ])

    # 加载 MNIST（假设已经将数据集下载到了 DATA_ROOT 下）
    # 注意：download=False 因为已本地下载，如果没下载可改为 True 自动下载
    train_dataset = datasets.MNIST(root=DATA_ROOT, train=True, transform=transform, download=False)
    test_dataset  = datasets.MNIST(root=DATA_ROOT, train=False, transform=transform, download=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    logger.info(f"Train set size: {len(train_dataset)}")
    logger.info(f"Test set size: {len(test_dataset)}")

    # 初始化模型、损失函数、优化器
    model = SimpleCNN(num_classes=10).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    logger.info("Start training...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = correct / total
        logger.info(f"Epoch [{epoch}/{EPOCHS}] - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}")

        # 可选：在每个 epoch 后简单验证（打印测试集 loss）
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                test_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
        test_loss /= len(test_dataset)
        test_acc = test_correct / test_total
        logger.info(f"Epoch [{epoch}] - Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")

    # 保存模型权重（简单保存最后一个 epoch）
    torch.save(model.state_dict(), 'model_v0.1_final.pth')
    logger.info("Training finished. Model saved as model_v0.1_final.pth")

if __name__ == "__main__":
    main()