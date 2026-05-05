import os
import random
import gradio as gr
from PIL import Image

from services.model_service import ModelService

print("🚀 Yapay Zeka Motoru ve ArcFace Arayüzü Başlatılıyor...")

# instantiate service which centralizes model, transforms and prediction logic
service = ModelService()
DATA_DIR = "images"


def get_random_turtle():
    if not service.class_names:
        return None, None
    random_class = random.choice(service.class_names)
    class_path = os.path.join(DATA_DIR, random_class)
    images_in_class = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.JPG'))]
    if images_in_class:
        random_image_name = random.choice(images_in_class)
        img_path = os.path.join(class_path, random_image_name)
        image = Image.open(img_path).convert('RGB')
        return image, random_class
    return None, None


def random_test_wrapper():
    img, true_class = get_random_turtle()
    if img:
        html, _ = service.predict_from_pil(img, true_label=true_class)
        return img, html
    return None, "Resim bulunamadı"


def manual_test_wrapper(img):
    html, _ = service.predict_from_pil(img, true_label=None, external_upload=True)
    return html


# --- GRADIO UI ---
APP_CSS = """
.gradio-container {
    background: radial-gradient(circle at top, #172036 0%, #0b1020 45%, #080b14 100%);
}
#main-wrap {
    max-width: 1380px;
    margin: 0 auto;
}
.panel-card {
    background: rgba(16, 23, 42, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 18px;
    padding: 16px 16px 14px;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.22);
}
.panel-title {
    font-size: 13px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #c7d2fe;
    margin-bottom: 10px;
    font-weight: 700;
}
.panel-hint {
    color: #cbd5e1;
    margin: 0 0 12px 0;
    font-size: 14px;
}
"""


with gr.Blocks() as demo:
    gr.Markdown(
        """
        <div id="main-wrap" style="text-align: center; padding-top: 6px; padding-bottom: 8px;">
            <h1 style="margin-bottom: 8px;">🐢 Kaplumbağa Biyometrik Tanıma</h1>
            <p style="margin: 0; color: #cbd5e1;">Veri setinden test edin ya da kendi görselinizi yükleyin.</p>
        </div>
        """
    )

    with gr.Tabs():
        with gr.TabItem("🎲 Veri Setinden Seç"):
            gr.Markdown("Rastgele bir örnek seçer ve sonucu anında karşılaştırır.")
            with gr.Row():
                rand_btn = gr.Button("Rastgele Örnek Getir ve Analiz Et", variant="primary")
            with gr.Row():
                with gr.Column(scale=1):
                    rand_img = gr.Image(type="pil", label="Seçilen Görsel", interactive=False, height=460)
                with gr.Column(scale=1):
                    gr.HTML("<div class='panel-card'><div class='panel-title'>Sistem Kararı</div><div class='panel-hint'>Karar ve güven tek kartta gösterilir.</div></div>")
                    rand_output_html = gr.HTML(label="Sistem Kararı")

            rand_btn.click(
                fn=random_test_wrapper,
                inputs=None,
                outputs=[rand_img, rand_output_html]
            )

        with gr.TabItem("📤 Dışarıdan Görsel Yükle"):
            gr.Markdown("Kendi bilgisayarınızdan bir fotoğraf yükleyin.")
            with gr.Row():
                with gr.Column(scale=1):
                    manual_img = gr.Image(type="pil", label="Fotoğraf Yükle", height=460)
                    manual_btn = gr.Button("🚀 Analiz Et", variant="primary")
                with gr.Column(scale=1):
                    gr.HTML("<div class='panel-card'><div class='panel-title'>Sistem Kararı</div><div class='panel-hint'>Yüklenen görsel için en belirgin eşleşme gösterilir.</div></div>")
                    manual_output_html = gr.HTML(label="Sistem Kararı")

            manual_btn.click(
                fn=manual_test_wrapper,
                inputs=[manual_img],
                outputs=[manual_output_html]
            )

if __name__ == "__main__":
    demo.launch(share=False, theme=gr.themes.Soft(), css=APP_CSS)