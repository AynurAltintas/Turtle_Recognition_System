import os
import csv
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from services.model_service import ModelService

def evaluate_system(data_dir="images", batch_size=16, output_csv="degerlendirme_raporu.csv"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Biyometrik Değerlendirme Başlıyor... (Cihaz: {device})")

    # --- 1. VERİ ÖN İŞLEME ---
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    if not os.path.exists(data_dir):
        print(f"HATA: '{data_dir}' klasörü bulunamadı!")
        return

    # Verisetini ve Dataloader'ı hazırla
    dataset = datasets.ImageFolder(data_dir, transform=val_transform)
    # DİKKAT: shuffle=False olmak ZORUNDA! Yoksa dosya isimleriyle tahminler birbirine karışır.
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    num_classes = len(dataset.classes)

    print(f"🐢 Toplam test edilecek fotoğraf: {len(dataset)}")
    print(f"🏷️ Toplam kaplumbağa sınıfı (ID): {num_classes}")
    print(f"📄 Sonuçlar detaylı analiz için '{output_csv}' dosyasına kaydedilecek...\n")

    # --- 2. MODEL SERVİSİNİ OLUŞTUR ---
    service = ModelService(data_dir=data_dir)

    # --- 3. TEST VE CSV YAZMA DÖNGÜSÜ ---
    correct = 0
    total = 0
    global_idx = 0 # dataset.samples içindeki dosya yollarını eşleştirmek için sayaç

    print("🔍 Görüntüler taranıyor, eşleştirmeler yapılıyor ve dosyaya yazılıyor...")
    
    # CSV dosyasını oluştur ve başlıkları yaz
    with open(output_csv, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Dosya Adi", "Gercek Kimlik", "Tahmin Edilen Kimlik", "Benzerlik Orani (%)", "Durum"])

        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(dataloader, start=1):
                images = images.to(device)
                labels = labels.to(device)

                # Use service to predict in batch (returns indices and similarity scores)
                predicted_cpu, similarities = service.predict_batch_tensors(images)
                labels_cpu = labels.cpu().numpy()

                # Batch içindeki her bir fotoğraf için işlemleri yap
                for i in range(len(labels_cpu)):
                    # Dosya yolunu ve sadece ismini al
                    file_path = dataset.samples[global_idx][0]
                    file_name = os.path.basename(file_path)
                    
                    true_label_name = dataset.classes[labels_cpu[i]]
                    pred_label_name = dataset.classes[predicted_cpu[i]]
                    
                    # Benzerliği 0-100 arası yüzdelik dilime çeviriyoruz
                    sim_percentage = max(0, similarities[i] * 100)
                    
                    # Doğru/Yanlış durumunu belirle
                    is_correct = "DOGRU" if true_label_name == pred_label_name else "YANLIS"
                    
                    # Rapor dosyasına satırı yaz
                    writer.writerow([file_name, true_label_name, pred_label_name, f"%{sim_percentage:.2f}", is_correct])
                    
                    total += 1
                    if is_correct == "DOGRU":
                        correct += 1
                    
                    global_idx += 1

                # İlerleme durumunu terminalde göster
                if batch_idx % 10 == 0 or batch_idx == len(dataloader):
                    print(f"\rİşlenen Batch: {batch_idx}/{len(dataloader)}", end="", flush=True)

    print("\n")

    # --- 6. KARNE (RAPOR) ---
    accuracy = 100 * correct / total
    print("=" * 50)
    print("📊 BİYOMETRİK SİSTEM PERFORMANS RAPORU")
    print("=" * 50)
    print(f"Toplam Test Edilen Görsel : {total}")
    print(f"✅ Doğru Tahminler        : {correct}")
    print(f"❌ Yanlış Tahminler       : {total - correct}")
    print("-" * 50)
    print(f"🌟 SİSTEM BAŞARI ORANI (Accuracy): %{accuracy:.2f}")
    print(f"📁 Detaylı Rapor Kaydedildi       : {output_csv}")
    print("=" * 50)

if __name__ == "__main__":
    evaluate_system(data_dir="images", batch_size=16)