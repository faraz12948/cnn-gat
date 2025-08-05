import os
import torch
import torch.nn as nn
import torch.nn.functional as F
# import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from torch_geometric.nn import GATConv

from torchvision import transforms
from PIL import Image

# Add this at the top if not already imported
from torch.utils.data import Dataset



class AlzheimerDataset(Dataset):
    def __init__(self, root_dir, transform=None, augment_classes=None):
        self.root_dir = root_dir
        self.transform = transform
        self.augment_classes = augment_classes if augment_classes else []
        self.data = []
        self.class_map = {"MildDemented": 0, "ModerateDemented": 1, "NonDemented": 2, "VeryMildDemented": 3}
        
        for label in os.listdir(root_dir):
            class_dir = os.path.join(root_dir, label)
            if os.path.isdir(class_dir):
                for img_file in os.listdir(class_dir):
                    self.data.append((os.path.join(class_dir, img_file), self.class_map[label]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label = self.data[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            if label in self.augment_classes:
                image = self.transform(image)
            else:
                # Only apply resizing + normalization to majority classes
                base_transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.5], std=[0.5])
                ])
                image = base_transform(image)

        return image, label



# --- CNN Feature Extractor ---
class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super(CNNFeatureExtractor, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),  # ← Change here
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )

    def forward(self, x):
        return self.features(x)


# --- GAT Classifier ---
class GATClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GATClassifier, self).__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=4, concat=True)
        self.gat2 = GATConv(4 * hidden_channels, out_channels, heads=1)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, edge_index):
        x = F.relu(self.gat1(x, edge_index))
        x = self.dropout(x)
        x = self.gat2(x, edge_index)
        return x


# --- Full Model ---
class AlzheimerGATModel(nn.Module):
    def __init__(self, num_classes):
        super(AlzheimerGATModel, self).__init__()
        self.cnn = CNNFeatureExtractor()
        self.gat = GATClassifier(in_channels=64, hidden_channels=32, out_channels=64)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x, edge_index):
        B = x.size(0)
        cnn_feat = self.cnn(x)  # (B, 64, 16, 16)
        B, C, H, W = cnn_feat.shape
        nodes = cnn_feat.view(B, C, -1).permute(0, 2, 1)  # (B, 256, 64)
        flat_nodes = nodes.reshape(-1, C)  # (B*256, 64)

        # Use edge_index directly since it's already batched properly
        gat_out = self.gat(flat_nodes, edge_index)
        gat_out = gat_out.view(B, H * W, -1)
        pooled = torch.mean(gat_out, dim=1)
        return self.classifier(pooled)



# --- Build Grid Graph (Static) ---
def build_grid_edge_index(h, w):
    edges = []
    for i in range(h):
        for j in range(w):
            node = i * w + j
            for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]:
                ni, nj = i + dx, j + dy
                if 0 <= ni < h and 0 <= nj < w:
                    neighbor = ni * w + nj
                    edges.append([node, neighbor])
    return torch.tensor(edges).t().contiguous()


# --- Cosine Similarity-Based Graph (Dynamic) ---
def build_cosine_edge_index(node_features, h=16, w=16, threshold=0.8):
    B, N, feature_dim = node_features.shape
    assert N == h * w, f"Expected {h*w} nodes, got {N}"
    edge_indices = []
    for b in range(B):
        x = node_features[b]
        sim_matrix = F.cosine_similarity(x.unsqueeze(1), x.unsqueeze(0), dim=2)
        edges = (sim_matrix > threshold).nonzero(as_tuple=False).T
        edges = edges[:, edges[0] != edges[1]]
        if edges.shape[1] == 0:
            edges = torch.tensor([[0], [1]], dtype=torch.long)
        edges += b * (h * w)  # ✅ Correct offset
        edge_indices.append(edges)
    return torch.cat(edge_indices, dim=1)




# --- Prepare Data ---
# Updated prepare_data function
def prepare_data(root, batch_size=32, val_split=0.2):
    class_map = {"MildDemented": 0, "ModerateDemented": 1, "NonDemented": 2, "VeryMildDemented": 3}
    augment_classes = [class_map["MildDemented"], class_map["ModerateDemented"], class_map["VeryMildDemented"]]

    augment_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    base_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    dataset = AlzheimerDataset(root_dir=root, transform=augment_transform, augment_classes=augment_classes)
    val_size = int(val_split * len(dataset))
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Apply only base transform for validation set
    val_dataset.dataset.transform = base_transform
    val_dataset.dataset.augment_classes = []  # Disable augmentation in validation

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, list(class_map.keys())


# --- Train with Early Stopping & Metrics ---
def train_model(model, train_loader, val_loader, device, class_counts, use_dynamic_graph=False, save_path='model.pt', epochs=20):
    class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
    class_weights = class_weights / class_weights.sum()
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    
    best_f1 = 0
    patience, max_patience = 0, 5

    for epoch in range(epochs):
        model.train()
        train_loss, correct, total = 0, 0, 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)

            if use_dynamic_graph:
                with torch.no_grad():
                    cnn_feat = model.cnn(x)
                    B, C, H, W = cnn_feat.shape
                    nodes = cnn_feat.view(B, C, -1).permute(0, 2, 1)  # (B, N, C)
                    edge_index = build_cosine_edge_index(nodes, h=H, w=W).to(device)

            else:
                edge_index = build_grid_edge_index(16, 16).to(device)

            optimizer.zero_grad()
            output = model(x, edge_index)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, pred = output.max(1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)

        # Validation metrics
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val, y_val = x_val.to(device), y_val.to(device)
                if use_dynamic_graph:
                    cnn_feat = model.cnn(x_val)
                    B, C, H, W = cnn_feat.shape
                    nodes = cnn_feat.view(B, C, -1).permute(0, 2, 1)  # (B, N, C)
                    edge_index = build_cosine_edge_index(nodes, h=H, w=W).to(device)

                else:
                    edge_index = build_grid_edge_index(16, 16).to(device)

                out = model(x_val, edge_index)
                pred = out.argmax(dim=1)
                y_true.extend(y_val.cpu().numpy())
                y_pred.extend(pred.cpu().numpy())

        f1 = f1_score(y_true, y_pred, average='macro')
        precision = precision_score(y_true, y_pred, average='macro')
        recall = recall_score(y_true, y_pred, average='macro')
        acc = np.mean(np.array(y_true) == np.array(y_pred))

        print(f"\nVal F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, Acc: {acc:.4f}")
        print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

        if f1 > best_f1:
            best_f1 = f1
            patience = 0
            torch.save(model.state_dict(), save_path)
            print("Model saved.")
        else:
            patience += 1
            if patience >= max_patience:
                print("Early stopping.")
                break


# --- Evaluation ---
def evaluate_model(model, dataloader, device, classes, save_path='model.pt'):
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()
    y_true, y_pred = [], []

    edge_index = build_grid_edge_index(16, 16).to(device)

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            out = model(x, edge_index)
            pred = out.argmax(dim=1)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=classes))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


# --- Main ---
if __name__ == '__main__':
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = './data/train'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    train_loader, val_loader, class_names = prepare_data(data_dir, 4)
    print(f"Classes: {class_names}")

    # Class counts (adjust as needed for your data)
    class_counts = [896, 64, 3200, 2240]

    model = AlzheimerGATModel(num_classes=len(class_names)).to(device)
    print(f"Model has {sum(p.numel() for p in model.parameters()):,} parameters")

    # Training
    train_model(model, train_loader, val_loader, device, class_counts, True)

    # Evaluation
    evaluate_model(model, val_loader, device, class_names)
