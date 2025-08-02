import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from torch_geometric.nn import GATConv
from torch_geometric.data import Data


# CNN Feature Extractor
class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super(CNNFeatureExtractor, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x64 -> 32x32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
            # Output: (B, 64, 16, 16)
        )

    def forward(self, x):
        return self.features(x)


# GAT Classifier
class GATClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_classes):
        super(GATClassifier, self).__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=4, concat=True)
        self.gat2 = GATConv(4 * hidden_channels, out_channels, heads=1)
        self.classifier = nn.Linear(out_channels, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, edge_index):
        # x shape: (batch_size * num_nodes, in_channels)
        # edge_index shape: (2, num_edges)
        
        x = F.relu(self.gat1(x, edge_index))
        x = self.dropout(x)
        x = self.gat2(x, edge_index)  # (batch_size * num_nodes, out_channels)
        
        return x


# Full Alzheimer Model
class AlzheimerGATModel(nn.Module):
    def __init__(self, num_classes):
        super(AlzheimerGATModel, self).__init__()
        self.cnn = CNNFeatureExtractor()
        self.gat = GATClassifier(in_channels=64, hidden_channels=32, out_channels=64, num_classes=num_classes)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x, edge_index):
        # x shape: (B, 1, 64, 64)
        batch_size = x.size(0)
        cnn_feat = self.cnn(x)  # shape: (B, 64, 16, 16)
        B, C, H, W = cnn_feat.shape
        
        # Reshape CNN features to create graph nodes
        # Each spatial location (H, W) becomes a node with C features
        nodes = cnn_feat.view(B, C, -1).permute(0, 2, 1).contiguous()  # (B, H*W, C) = (B, 256, 64)
        
        # Flatten nodes for GAT processing: (B * H*W, C)
        nodes_flat = nodes.view(-1, C)  # (B * 256, 64)
        
        # Create batch indices for proper graph batching
        num_nodes_per_graph = H * W  # 256
        
        # Expand edge_index for batch processing
        batch_edge_indices = []
        for b in range(batch_size):
            offset = b * num_nodes_per_graph
            batch_edge_index = edge_index + offset
            batch_edge_indices.append(batch_edge_index)
        
        # Concatenate all batch edge indices
        full_edge_index = torch.cat(batch_edge_indices, dim=1)
        
        # Pass through GAT
        gat_out = self.gat(nodes_flat, full_edge_index)  # (B * 256, 64)
        
        # Reshape back to batch format
        gat_out = gat_out.view(batch_size, num_nodes_per_graph, -1)  # (B, 256, 64)
        
        # Global pooling: average all node features for each batch
        pooled = torch.mean(gat_out, dim=1)  # (B, 64)
        
        # Final classification
        out = self.classifier(pooled)  # (B, num_classes)
        
        return out


def build_fully_connected_edge_index(n):
    """Build a fully connected graph edge index for n nodes"""
    edges = []
    for i in range(n):
        for j in range(n):
            if i != j:  # Exclude self-loops for now
                edges.append([i, j])
    
    if len(edges) == 0:
        # Handle case with single node
        edges = [[0, 0]]
    
    edge_index = torch.tensor(edges).t().contiguous()
    return edge_index


def build_grid_edge_index(h, w):
    """Build a grid-based edge index (more efficient than fully connected)"""
    edges = []
    
    def get_neighbors(i, j, h, w):
        neighbors = []
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        for di, dj in directions:
            ni, nj = i + di, j + dj
            if 0 <= ni < h and 0 <= nj < w:
                neighbors.append(ni * w + nj)
        return neighbors
    
    for i in range(h):
        for j in range(w):
            node_id = i * w + j
            neighbors = get_neighbors(i, j, h, w)
            for neighbor in neighbors:
                edges.append([node_id, neighbor])
    
    if len(edges) == 0:
        edges = [[0, 0]]
    
    edge_index = torch.tensor(edges).t().contiguous()
    return edge_index


def prepare_data(root, batch_size=1):
    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])  # Normalize to [-1, 1]
    ])
    dataset = ImageFolder(root=root, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader, dataset.classes


def train_model(model, dataloader, device, save_path='alzheimer_model.pt', epochs=10):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    model.train()
    
    # Pre-compute edge index (same for all images since we use spatial structure)
    # Using grid connectivity instead of fully connected for efficiency
    edge_index = build_grid_edge_index(16, 16).to(device)  # 16x16 spatial grid
    
    print(f"Edge index shape: {edge_index.shape}")
    print(f"Max edge index: {edge_index.max().item()}, Expected max: {16*16-1}")
    
    for epoch in range(epochs):
        epoch_loss = 0
        correct = 0
        total = 0
        
        progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}')
        
        for batch_idx, (x, y) in enumerate(progress_bar):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            output = model(x, edge_index)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = output.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        scheduler.step()
        avg_loss = epoch_loss / len(dataloader)
        accuracy = 100. * correct / total
        
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")

    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")


def evaluate_model(model, dataloader, device, classes, save_path='alzheimer_model.pt'):
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()

    y_true, y_pred = [], []
    
    # Use the same edge index as in training
    edge_index = build_grid_edge_index(16, 16).to(device)

    with torch.no_grad():
        for x, y in tqdm(dataloader, desc='Evaluating'):
            x = x.to(device)
            
            output = model(x, edge_index)
            pred = output.argmax(dim=1)

            y_true.extend(y.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=classes))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    
    # Calculate and print accuracy
    accuracy = np.mean(np.array(y_true) == np.array(y_pred))
    print(f"\nOverall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")


if __name__ == '__main__':
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    data_dir = './data/train'  # replace with your dataset folder
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    try:
        dataloader, class_names = prepare_data(data_dir, batch_size=8)  # Increased batch size
        print(f"Classes found: {class_names}")
        print(f"Number of classes: {len(class_names)}")
        
        model = AlzheimerGATModel(num_classes=len(class_names)).to(device)
        
        # Print model info
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

        print("\nStarting training...")
        train_model(model, dataloader, device, epochs=20)
        
        print("\nStarting evaluation...")
        evaluate_model(model, dataloader, device, class_names)
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()