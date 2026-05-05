import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# TRANSFORM (Sadece en net haliyle kırp ve normalize et)
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])

dataset = datasets.ImageFolder("images", transform=transform)

loader = DataLoader(dataset, batch_size=1, shuffle=False)

# MODEL MİMARİSİ
model = models.efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features

model.classifier[1] = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(in_features, 512, bias=False), 
    nn.LayerNorm(512)                      
)

checkpoint = torch.load("models/turtle_model_arcface.pth", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])

model = model.to(device)
model.eval()

embeddings = []
labels = []

print(f"📦 Veri tabanı oluşturuluyor... (Cihaz: {device})")

with torch.no_grad():
    for img, label in loader:
        img = img.to(device)
        
        # Vektörü al
        vec = model(img)
        
        # ArcFace'in çalışabilmesi için L2 Normalizasyon şarttır
        vec = F.normalize(vec, p=2, dim=1)
        
        vec = vec.cpu().numpy().flatten()
        embeddings.append(vec)
        labels.append(label.item())

X = np.array(embeddings)
y = np.array(labels)
os.makedirs("data", exist_ok=True)

np.save("data/turtle_vectors.npy", X)
np.save("data/turtle_ids.npy", y)

print(f"✅ İşlem Tamamlandı! Veritabanına {len(X)} adet kaplumbağa vektörü kaydedildi.")