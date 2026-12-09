"""Gradio Demo comparing Feature Extraction vs. Fine-tuning with Grad-CAM & MediaPipe."""

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD
from src.gradcam import GradCAM, overlay_gradcam
from src.models import build_model, get_target_conv_layer


EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def _load_checkpoint(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch = ckpt["arch"]
    mode = ckpt["mode"]
    class_names = ckpt["class_names"]

    model = build_model(arch=arch, num_classes=len(class_names), mode="fine_tuning_full")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, arch, mode, class_names


def crop_hand_mediapipe(pil_img: Image.Image, padding: float = 0.25) -> Image.Image:
    """Detect and crop the largest hand region using MediaPipe Hands; fallback to original."""
    try:
        import mediapipe as mp
        hands_module = mp.solutions.hands
    except (ImportError, AttributeError):
        return pil_img

    img_rgb = np.array(pil_img.convert("RGB"))
    h, w, _ = img_rgb.shape

    with hands_module.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.4,
    ) as hands:
        results = hands.process(img_rgb)

    if not results.multi_hand_landmarks:
        return pil_img

    landmarks = results.multi_hand_landmarks[0].landmark
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    box_w = x_max - x_min
    box_h = y_max - y_min
    side = max(box_w, box_h) * (1.0 + padding * 2.0)

    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    left = max(0, int(cx - side / 2.0))
    top = max(0, int(cy - side / 2.0))
    right = min(w, int(cx + side / 2.0))
    bottom = min(h, int(cy + side / 2.0))

    if right <= left or bottom <= top:
        return pil_img
    return pil_img.crop((left, top, right, bottom))


def _predict_with_gradcam(
    model: torch.nn.Module,
    arch: str,
    class_names,
    pil_img: Image.Image,
    device: torch.device,
) -> Tuple[Dict[str, float], Image.Image]:
    input_tensor = EVAL_TRANSFORM(pil_img.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    top_k = min(3, len(class_names))
    top_indices = np.argsort(probs)[::-1][:top_k]
    conf_dict = {class_names[i]: float(probs[i]) for i in top_indices}

    target_layer = get_target_conv_layer(model, arch)
    cam = GradCAM(model, target_layer)
    try:
        heatmap = cam.generate(input_tensor, class_idx=int(top_indices[0]))
    finally:
        cam.remove_hooks()

    cam_img = overlay_gradcam(pil_img, heatmap)
    return conf_dict, cam_img


def create_demo(
    pet_fe_ckpt: Optional[str],
    pet_ft_ckpt: Optional[str],
    asl_fe_ckpt: Optional[str],
    asl_ft_ckpt: Optional[str],
) -> gr.Blocks:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pet_fe = _load_checkpoint(pet_fe_ckpt, device) if pet_fe_ckpt and Path(pet_fe_ckpt).exists() else None
    pet_ft = _load_checkpoint(pet_ft_ckpt, device) if pet_ft_ckpt and Path(pet_ft_ckpt).exists() else None
    asl_fe = _load_checkpoint(asl_fe_ckpt, device) if asl_fe_ckpt and Path(asl_fe_ckpt).exists() else None
    asl_ft = _load_checkpoint(asl_ft_ckpt, device) if asl_ft_ckpt and Path(asl_ft_ckpt).exists() else None

    def infer_pet(image: Image.Image):
        if image is None:
            return {}, None, {}, None
        fe_out = _predict_with_gradcam(pet_fe[0], pet_fe[1], pet_fe[3], image, device) if pet_fe else ({}, None)
        ft_out = _predict_with_gradcam(pet_ft[0], pet_ft[1], pet_ft[3], image, device) if pet_ft else ({}, None)
        return fe_out[0], fe_out[1], ft_out[0], ft_out[1]

    def infer_asl(image: Image.Image, use_mediapipe: bool):
        if image is None:
            return None, {}, None, {}, None
        processed = crop_hand_mediapipe(image) if use_mediapipe else image
        fe_out = _predict_with_gradcam(asl_fe[0], asl_fe[1], asl_fe[3], processed, device) if asl_fe else ({}, None)
        ft_out = _predict_with_gradcam(asl_ft[0], asl_ft[1], asl_ft[3], processed, device) if asl_ft else ({}, None)
        return processed, fe_out[0], fe_out[1], ft_out[0], ft_out[1]

    with gr.Blocks(title="EE4346: Feature Extraction vs. Fine-tuning Demo") as demo:
        gr.Markdown("# EE4346: Feature Extraction vs. Fine-tuning in Transfer Learning")
        gr.Markdown("So sánh trực tiếp kết quả dự đoán (Top-3) và vùng chú ý **Grad-CAM** giữa hai chiến lược.")

        with gr.Tab("1. Chó & Mèo (Miền gần ImageNet)"):
            pet_in = gr.Image(type="pil", sources=["upload"], label="Upload ảnh Chó/Mèo")
            pet_btn = gr.Button("Phân tích ảnh Chó/Mèo", variant="primary")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Feature Extraction (Đóng băng backbone)")
                    pet_fe_lbl = gr.Label(num_top_classes=3, label="Top-3 Dự đoán (FE)")
                    pet_fe_cam = gr.Image(type="pil", label="Grad-CAM (FE)")
                with gr.Column():
                    gr.Markdown("### Fine-tuning (Mở khóa & Differential LR)")
                    pet_ft_lbl = gr.Label(num_top_classes=3, label="Top-3 Dự đoán (FT)")
                    pet_ft_cam = gr.Image(type="pil", label="Grad-CAM (FT)")
            pet_btn.click(
                fn=infer_pet,
                inputs=[pet_in],
                outputs=[pet_fe_lbl, pet_fe_cam, pet_ft_lbl, pet_ft_cam],
            )

        with gr.Tab("2. Ngôn ngữ ký hiệu ASL (Miền khác ImageNet)"):
            with gr.Row():
                asl_in = gr.Image(type="pil", sources=["webcam", "upload"], label="Chụp Webcam hoặc Upload ảnh tay")
                asl_crop_preview = gr.Image(type="pil", label="Ảnh bàn tay sau khi cắt (MediaPipe)")
            asl_mp_chk = gr.Checkbox(value=True, label="Tự động cắt vùng bàn tay bằng MediaPipe Hands (khuyên dùng cho Webcam)")
            asl_btn = gr.Button("Nhận diện ký hiệu", variant="primary")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Feature Extraction (Đóng băng backbone)")
                    asl_fe_lbl = gr.Label(num_top_classes=3, label="Top-3 Dự đoán (FE)")
                    asl_fe_cam = gr.Image(type="pil", label="Grad-CAM (FE)")
                with gr.Column():
                    gr.Markdown("### Fine-tuning (Mở khóa & Differential LR)")
                    asl_ft_lbl = gr.Label(num_top_classes=3, label="Top-3 Dự đoán (FT)")
                    asl_ft_cam = gr.Image(type="pil", label="Grad-CAM (FT)")
            asl_btn.click(
                fn=infer_asl,
                inputs=[asl_in, asl_mp_chk],
                outputs=[asl_crop_preview, asl_fe_lbl, asl_fe_cam, asl_ft_lbl, asl_ft_cam],
            )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch EE4346 Gradio Demo")
    parser.add_argument("--pet_fe", default="./outputs/checkpoints/pet_resnet50_feature_extraction_100pct.pth")
    parser.add_argument("--pet_ft", default="./outputs/checkpoints/pet_resnet50_fine_tuning_full_100pct.pth")
    parser.add_argument("--asl_fe", default="./outputs/checkpoints/asl_resnet50_feature_extraction_100pct.pth")
    parser.add_argument("--asl_ft", default="./outputs/checkpoints/asl_resnet50_fine_tuning_full_100pct.pth")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link (for Colab)")
    args = parser.parse_args()

    demo = create_demo(args.pet_fe, args.pet_ft, args.asl_fe, args.asl_ft)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
