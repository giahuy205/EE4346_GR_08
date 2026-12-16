"""Super-simple local webcam web demo for ASL letter recognition (Fine-tuning Partial)."""

import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD
from src.models import build_model


EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <title>EE4346 - Demo ASL (Fine-tuning Partial)</title>
  <style>
    body { font-family: Arial, sans-serif; background: #f8fafc; color: #0f172a; text-align: center; margin: 24px; }
    .wrap { max-width: 720px; margin: 0 auto; background: #fff; padding: 20px; border-radius: 12px; box-shadow: 0 2px 12px rgba(0,0,0,0.08); }
    .cam-box { position: relative; display: inline-block; }
    video { width: 420px; height: 315px; border-radius: 10px; background: #000; transform: scaleX(-1); }
    .guide { position: absolute; left: 50%; top: 50%; width: 210px; height: 210px; transform: translate(-50%, -50%); border: 3px dashed #22c55e; border-radius: 8px; pointer-events: none; }
    .controls { margin: 14px 0; }
    button { padding: 10px 18px; font-size: 15px; font-weight: bold; border: none; border-radius: 8px; cursor: pointer; background: #2563eb; color: #fff; margin: 0 6px; }
    button.stop { background: #dc2626; }
    .result { font-size: 28px; font-weight: bold; color: #16a34a; margin-top: 10px; }
    .top3 { font-size: 15px; color: #475569; margin-top: 6px; }
  </style>
</head>
<body>
  <div class="wrap">
    <h2>Demo Nhận Diện Chữ Cái ASL (Fine-tuning Partial)</h2>
    <p>Đưa bàn tay vào trong <b>khung xanh</b> rồi bấm Chụp hoặc Bật nhận diện liên tục.</p>
    <div class="cam-box">
      <video id="video" autoplay playsinline></video>
      <div class="guide"></div>
    </div>
    <canvas id="canvas" width="224" height="224" style="display:none;"></canvas>
    <div class="controls">
      <button onclick="predictOnce()">Nhận diện 1 lần</button>
      <button id="autoBtn" onclick="toggleAuto()">Bật nhận diện liên tục</button>
    </div>
    <div id="result" class="result">Chờ nhận diện...</div>
    <div id="top3" class="top3"></div>
  </div>
  <script>
    const video = document.getElementById('video');
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');
    let timer = null;

    navigator.mediaDevices.getUserMedia({ video: true })
      .then(stream => { video.srcObject = stream; })
      .catch(err => { document.getElementById('result').innerText = 'Không mở được webcam: ' + err; });

    async function predictOnce() {
      const vw = video.videoWidth, vh = video.videoHeight;
      if (!vw || !vh) return;
      const side = Math.min(vw, vh) * 0.65;
      const sx = (vw - side) / 2, sy = (vh - side) / 2;
      ctx.drawImage(video, sx, sy, side, side, 0, 0, 224, 224);
      const dataUrl = canvas.toDataURL('image/jpeg', 0.9);

      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: dataUrl })
      });
      const data = await res.json();
      if (data.error) {
        document.getElementById('result').innerText = data.error;
        return;
      }
      document.getElementById('result').innerText = `Chữ cái: ${data.top1.label} (${data.top1.conf}%)`;
      document.getElementById('top3').innerText = 'Top 3: ' + data.top3.map(x => `${x.label}: ${x.conf}%`).join(' | ');
    }

    function toggleAuto() {
      const btn = document.getElementById('autoBtn');
      if (timer) {
        clearInterval(timer);
        timer = null;
        btn.innerText = 'Bật nhận diện liên tục';
        btn.classList.remove('stop');
      } else {
        timer = setInterval(predictOnce, 600);
        btn.innerText = 'Dừng nhận diện';
        btn.classList.add('stop');
      }
    }
  </script>
</body>
</html>
"""


def load_asl_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch = ckpt["arch"]
    class_names = ckpt["class_names"]
    model = build_model(arch=arch, num_classes=len(class_names), mode="fine_tuning_partial")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names


def make_handler(model, class_names, device):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))

        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            b64_data = body["image"].split(",", 1)[1]
            img = Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")

            inp = EVAL_TRANSFORM(img).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = F.softmax(model(inp), dim=1).squeeze(0)
                vals, idxs = probs.topk(3)

            top3 = [
                {"label": class_names[int(i)], "conf": round(float(v) * 100, 1)}
                for v, i in zip(vals, idxs)
            ]
            resp = json.dumps({"top1": top3[0], "top3": top3}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            return

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Simple ASL Webcam Demo")
    parser.add_argument(
        "--ckpt",
        default="./outputs/checkpoints/asl_resnet50_fine_tuning_partial_100pct.pth",
        help="Path to fine_tuning_partial checkpoint (.pth)",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {ckpt_path}\n"
            "Hãy tải file asl_resnet50_fine_tuning_partial_100pct.pth từ Google Drive vào outputs/checkpoints/ "
            "hoặc truyền --ckpt <đường-dẫn-file.pth>."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_asl_model(ckpt_path, device)
    server = HTTPServer(("127.0.0.1", args.port), make_handler(model, class_names, device))
    print(f"ASL Webcam Demo đang chạy tại: http://127.0.0.1:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
