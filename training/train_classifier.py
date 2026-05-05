import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from pytorch_metric_learning import losses
from torch.utils.data import DataLoader, random_split, Dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2), # Saturation eklendi
    transforms.ToTensor(),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

# --- DİNAMİK VERİ BÖLME İÇİN SARMALAYICI SINIF ---
class CustomDatasetWrapper(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        image, label = self.subset[index]
        if self.transform:
            image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.subset)


base_dataset = datasets.ImageFolder("images")

# Sınıf sayısını (kaplumbağa ID'lerini) base_dataset'ten çek
num_classes = len(base_dataset.classes)

# Veriyi %80 Train, %20 Val olacak şekilde rastgele böl
train_size = int(0.8 * len(base_dataset))
val_size = len(base_dataset) - train_size
train_subset, val_subset = random_split(base_dataset, [train_size, val_size])

train_dataset = CustomDatasetWrapper(train_subset, transform=train_transform)
val_dataset = CustomDatasetWrapper(val_subset, transform=val_transform)


train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

# Gradyan Biriktirme Adımı (4 batch * 8 adım = 32 Efektif Batch Size)
accumulation_steps = 8

# --- MODEL MİMARİSİ ---
model = models.efficientnet_b0(weights='DEFAULT')
in_features = model.classifier[1].in_features


model.classifier[1] = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(in_features, 512, bias=False), 
    nn.LayerNorm(512)                      
)
model = model.to(device)

embedding_size = 512 


criterion = losses.ArcFaceLoss(
    num_classes=num_classes,
    embedding_size=embedding_size,
    margin=0.30,  
    scale=64.0    
).to(device)


optimizer = optim.AdamW([
    {'params': model.features.parameters(), 'lr': 1e-5},
    {'params': model.classifier.parameters(), 'lr': 5e-4}, 
    {'params': criterion.parameters(), 'lr': 1e-4}
], weight_decay=1e-3)


epochs = 40
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

best_acc = 0.0

print(f"🚀 ArcFace Biyometrik Eğitimi Başlıyor... (Device: {device})")
print(f"Train görüntüleri: {len(train_dataset)} | Val görüntüleri: {len(val_dataset)} | Train batch: {len(train_loader)}", flush=True)

# === EĞİTİM DÖNGÜSÜ ===
for epoch in range(epochs):
    model.train()
    running_loss = 0
    total_batches = len(train_loader)
    
    # Gradyanları döngünün en başında bir kere sıfırlıyoruz
    optimizer.zero_grad()
    
    for batch_idx, (images, labels) in enumerate(train_loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        embeddings = model(images)
        loss = criterion(embeddings, labels)
        
        # Matematiksel denge için loss'u biriktirme adımına bölüyoruz
        loss = loss / accumulation_steps
        loss.backward()
        
        if batch_idx % accumulation_steps == 0 or batch_idx == total_batches:
            optimizer.step()
            optimizer.zero_grad()
        
        running_loss += loss.item() * accumulation_steps

        print(f"\rEpoch {epoch+1}/{epochs} - Batch {batch_idx}/{total_batches} - Loss: {loss.item() * accumulation_steps:.4f}", end="", flush=True)

    print()

    # === VALIDATION (DOĞRULAMA) ===
    model.eval()
    correct = 0
    total = 0       
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            embeddings = model(images)
            
            logits = criterion.get_logits(embeddings)
            _, predicted = torch.max(logits.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    acc = 100 * correct / total
    avg_loss = running_loss / len(train_loader)
    
    print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val Accuracy: %{acc:.2f}")

    # Her epoch bittiğinde öğrenme oranını güncelle
    scheduler.step()

    # === CHECKPOINTING ===
    if acc > best_acc:
        print(f"🌟 Yeni rekor! Başarı %{best_acc:.2f} -> %{acc:.2f}. Model Kaydediliyor...")
        best_acc = acc
        os.makedirs("models", exist_ok=True)    
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'arcface_state_dict': criterion.state_dict(),
        }, "models/turtle_model_arcface.pth")

print(f"\nEğitim Tamamlandı! En yüksek ArcFace Başarısı: %{best_acc:.2f}")