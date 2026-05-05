import os
import torch
import torch.nn as nn
from html import escape
from torchvision import transforms, models
from pytorch_metric_learning import losses
from PIL import Image


class ModelService:
    def __init__(self, data_dir="images", checkpoint_path="models/turtle_model_arcface.pth", device=None):
        self.data_dir = data_dir
        self.checkpoint_path = checkpoint_path
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

        # class names
        try:
            self.class_names = sorted([d for d in os.listdir(self.data_dir) if os.path.isdir(os.path.join(self.data_dir, d))])
        except Exception:
            self.class_names = []

        # model + criterion
        self.model = models.efficientnet_b0(weights=None)
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 512, bias=False),
            nn.LayerNorm(512)
        )
        self.model = self.model.to(self.device)

        self.criterion = losses.ArcFaceLoss(
            num_classes=len(self.class_names) if len(self.class_names) > 0 else 400,
            embedding_size=512,
            margin=0.30,
            scale=64.0
        ).to(self.device)

        if os.path.exists(self.checkpoint_path):
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            try:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.criterion.load_state_dict(checkpoint['arcface_state_dict'])
            except Exception:
                pass

        self.model.eval()

        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def _map_confidence(self, similarity_score, alt_esik=0.15, ust_esik=0.45):
        if similarity_score <= alt_esik:
            return 0.0
        if similarity_score >= ust_esik:
            return 100.0
        return ((similarity_score - alt_esik) / (ust_esik - alt_esik)) * 100.0

    def _precheck_dataset_membership(self, confidence_pct, similarity_score, margin_score):
        if confidence_pct < 20.0 or similarity_score < 0.20:
            return "VERİ SETİ DIŞI", "Bu görsel veri setindeki kaplumbağalardan biri gibi görünmüyor."
        if margin_score < 0.03:
            return "BELİRSİZ", "En yakın iki sınıf birbirine çok yakın; görselde başka nesne veya karışıklık olabilir."
        return "VERİ SETİ İÇİ", "Görsel veri setindeki kaplumbağa örneklerinden biriyle uyumlu görünüyor."

    def _render_result_html(self, status, predicted_label, confidence_pct, detail_text, precheck_status=None, precheck_text=None, show_confidence=True):
        if status == "DOĞRU":
            accent = "#4ade80"
            badge_bg = "rgba(74, 222, 128, 0.14)"
        elif status == "YANLIŞ":
            accent = "#fb7185"
            badge_bg = "rgba(251, 113, 133, 0.14)"
        elif status == "VERİ SETİ DIŞI":
            accent = "#ef4444"
            badge_bg = "rgba(239, 68, 68, 0.16)"
        elif status == "BELİRSİZ":
            accent = "#f59e0b"
            badge_bg = "rgba(245, 158, 11, 0.14)"
        else:
            accent = "#f59e0b"
            badge_bg = "rgba(245, 158, 11, 0.14)"

        fill_pct = max(0.0, min(100.0, confidence_pct))
        safe_label = escape(str(predicted_label))
        safe_detail = escape(str(detail_text))

        precheck_html = (
            f'<div style="margin-bottom:12px; padding:10px 12px; border-radius:12px; background:rgba(255,255,255,0.06); color:#e2e8f0; font-size:13px; line-height:1.45;">'
            f'<strong style="color:#fff;">Ön Kontrol:</strong> {escape(str(precheck_status))} · {escape(str(precheck_text))}</div>'
            if precheck_status else ""
        )

        confidence_html = ""
        if show_confidence:
            confidence_html = f"""
            <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:8px; font-size:14px;">
                <span style="color:#dbe4f0; font-weight:600;">Güven Skoru</span>
                <span style="color:#ffffff; font-weight:800;">%{confidence_pct:.1f}</span>
            </div>
            <div style="width:100%; height:12px; background:rgba(255,255,255,0.08); border-radius:999px; overflow:hidden;">
                <div style="width:{fill_pct:.1f}%; height:100%; background:linear-gradient(90deg, {accent} 0%, #60a5fa 100%); border-radius:999px;"></div>
            </div>
            """

        return f"""
        <div style="
            background: linear-gradient(180deg, rgba(16, 23, 42, 0.98) 0%, rgba(21, 30, 51, 0.98) 100%);
            border: 1px solid {accent}33;
            border-radius: 18px;
            padding: 18px 20px 20px;
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.28);
            color: #f8fafc;
            min-height: 190px;
        ">
            <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px;">
                <div style="font-size:12px; letter-spacing:0.12em; text-transform:uppercase; color:{accent}; font-weight:700;">Sonuç</div>
                <div style="padding:7px 13px; border-radius:999px; background:{badge_bg}; color:{accent}; font-size:13px; font-weight:800;">{status}</div>
            </div>
            {precheck_html}
            <div style="font-size:30px; line-height:1.1; font-weight:800; margin-bottom:10px;">ID: {safe_label}</div>
            <div style="color:#cbd5e1; font-size:14px; line-height:1.55; margin-bottom:16px;">{safe_detail}</div>
            {confidence_html}
        </div>
        """

    def predict_from_pil(self, image: Image.Image, true_label=None, external_upload=False):
        """Predict from a PIL Image. Returns (html_output, confidence_dict).
        confidence_dict maps label -> float between 0.0-1.0 for Gradio label component."""
        if image is None:
            return "<div style='color:#fb7185; font-weight:700;'>Görsel bulunamadı.</div>", {}

        image = image.convert('RGB')
        input_tensor = self.val_transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            embeddings = self.model(input_tensor)
            logits = self.criterion.get_logits(embeddings)
            max_logits, predicted_idx = torch.max(logits.data, 1)

            similarity_score = (max_logits.item() / 64.0)
            sorted_logits, _ = torch.sort(logits.data, descending=True)
            second_similarity_score = (sorted_logits[0, 1].item() / 64.0) if sorted_logits.shape[1] > 1 else similarity_score
            predicted_label = self.class_names[predicted_idx.item()] if self.class_names else str(predicted_idx.item())

            gercek_guven_orani = self._map_confidence(similarity_score)
            ikinci_olasilik_orani = self._map_confidence(second_similarity_score)

        if true_label:
            status = "DOĞRU" if predicted_label == true_label else "YANLIŞ"
            detail_text = f"Gerçek ID: {true_label} · Tahmin edilen ID: {predicted_label}"
            if gercek_guven_orani < 20.0:
                detail_text += " · Güven düşük"
            precheck_status = None
            precheck_text = None
        else:
            precheck_status, precheck_text = self._precheck_dataset_membership(
                gercek_guven_orani,
                similarity_score,
                similarity_score - second_similarity_score,
            )
            if precheck_status == "VERİ SETİ DIŞI":
                status = precheck_status
                detail_text = precheck_text
            elif gercek_guven_orani < 20.0:
                status = "BELİRSİZ"
                detail_text = f"{precheck_text} · En yakın eşleşme: {predicted_label}"
            else:
                status = "EŞLEŞME"
                detail_text = f"{precheck_text} · En yakın eşleşme: {predicted_label}"

        show_confidence = status != "VERİ SETİ DIŞI"

        html_output = self._render_result_html(
            status,
            predicted_label,
            gercek_guven_orani,
            detail_text,
            precheck_status=precheck_status if external_upload and not true_label else None,
            precheck_text=precheck_text if external_upload and not true_label else None,
            show_confidence=show_confidence,
        )

        return html_output, {f"ID: {predicted_label}": gercek_guven_orani / 100.0}

    def predict_batch_tensors(self, images_tensor):
        """Accepts a batch tensor already on device. Returns (predicted_indices, similarity_scores)
        similarity_scores are raw similarity_score values (not percent) as floats."""
        images_tensor = images_tensor.to(self.device)
        with torch.no_grad():
            embeddings = self.model(images_tensor)
            logits = self.criterion.get_logits(embeddings)
            max_logits, predicted = torch.max(logits.data, 1)
            similarities = (max_logits / 64.0).cpu().numpy()
            predicted_cpu = predicted.cpu().numpy()
        return predicted_cpu, similarities
