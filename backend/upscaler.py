import os
import cv2
import csv
import torch
import numpy as np
import subprocess
import datetime
from PIL import Image
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.archs.srvgg_arch import SRVGGNetCompact
from gfpgan import GFPGANer
from backend.logger import get_logger

log = get_logger("upscaler")

class JobCancelledError(Exception):
    """Raised inside the upscaler when a cancel request is received."""
    pass

class ImageUpscaler:
    def __init__(self, models_dir="models", job_logger=None):
        self.jl = job_logger or get_logger("upscaler")

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            msg = "Using Apple Silicon GPU (MPS) for inference."
            self.jl.info(msg); log.info(msg)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            msg = "Using NVIDIA CUDA GPU for inference."
            self.jl.info(msg); log.info(msg)
        else:
            self.device = torch.device("cpu")
            msg = "Using CPU for inference."
            self.jl.info(msg); log.info(msg)

        self.models_dir = os.path.abspath(models_dir)
        self.upsampler_x4 = None
        self.upsampler_x2 = None
        self.face_enhancer = None
        self.codeformer_enhancer = None
        self.face_detector = None

        backend_dir = os.path.dirname(os.path.abspath(__file__))
        self.vulkan_path = os.path.join(backend_dir, "bin", "realesrgan-ncnn-vulkan")
        self.use_vulkan = False

        if self.device.type == "cpu" and os.path.exists(self.vulkan_path):
            self.use_vulkan = True
            msg = "Vulkan binary detected. Using GPU acceleration for Intel Mac."
            self.jl.info(msg); log.info(msg)

    def _init_upsampler(self, scale=4, conservative=False):
        tile = 200 if conservative else 400
        pre_pad = 0 if conservative else 10

        if scale == 4 and not self.upsampler_x4:
            model_path_v1 = os.path.join(self.models_dir, "RealESRGAN_x4plus.pth")
            model_path_v3 = os.path.join(self.models_dir, "realesr-general-x4v3.pth")
            use_v1 = os.path.exists(model_path_v1)
            model_path = model_path_v1 if use_v1 else model_path_v3
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}. Run setup.sh first.")
            if use_v1:
                self.jl.info("Loading RealESRGAN_x4plus model%s…", " (conservative)" if conservative else "")
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            else:
                self.jl.info("Loading realesr-general-x4v3 model (fallback)…")
                model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type='prelu')
            self.upsampler_x4 = RealESRGANer(
                scale=4, model_path=model_path, model=model,
                tile=tile, tile_pad=10, pre_pad=pre_pad,
                half=(self.device.type != "cpu"), device=self.device
            )
            model_name = "RealESRGAN_x4plus" if use_v1 else "realesr-general-x4v3"
            self.jl.info("%s model loaded (tile=%s, pre_pad=%s)", model_name, tile, pre_pad)

        elif scale == 2 and not self.upsampler_x2:
            model_path = os.path.join(self.models_dir, "RealESRGAN_x2plus.pth")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}. Run setup.sh first.")
            self.jl.info("Loading RealESRGAN_x2plus model…")
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
            self.upsampler_x2 = RealESRGANer(
                scale=2, model_path=model_path, model=model,
                tile=tile, tile_pad=10, pre_pad=0,
                half=(self.device.type != "cpu"), device=self.device
            )
            self.jl.info("RealESRGAN_x2plus model loaded (tile=%s)", tile)

    def _init_face_enhancer(self):
        if not self.face_enhancer:
            model_path = os.path.join(self.models_dir, "GFPGANv1.4.pth")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}. Run setup.sh first.")
            self.jl.info("Loading GFPGANv1.4 face enhancer…")
            self.face_enhancer = GFPGANer(
                model_path=model_path, upscale=1, arch='clean',
                channel_multiplier=2, device=self.device
            )
            self.jl.info("GFPGAN face enhancer loaded")

    def _init_codeformer_enhancer(self):
        if not self.codeformer_enhancer:
            model_path = os.path.join(self.models_dir, "codeformer.pth")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"CodeFormer model not found: {model_path}. Run setup.sh first.")
            self.jl.info("Loading CodeFormer face enhancer…")
            from backend.codeformer_enhancer import CodeFormerer
            self.codeformer_enhancer = CodeFormerer(
                model_path=model_path, device=self.device
            )
            self.jl.info("CodeFormer face enhancer loaded")

    def _init_face_detector(self):
        if not self.face_detector:
            from facexlib.detection import init_detection_model
            self.jl.info("Initializing RetinaFace face detector…")
            self.face_detector = init_detection_model(
                'retinaface_resnet50', half=False, device=self.device
            )
            self.jl.info("Face detector loaded")

    def _enhance_vulkan(self, input_path, output_path, scale):
        self.jl.info("Running Vulkan upscale (%sx)…", scale)
        if scale == 8:
            temp_output = output_path + ".tmp.png"
            cmd1 = [self.vulkan_path, "-i", input_path, "-o", temp_output, "-s", "4", "-n", "realesrgan-x4plus"]
            subprocess.run(cmd1, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            cmd2 = [self.vulkan_path, "-i", temp_output, "-o", output_path, "-s", "2", "-n", "realesrgan-x4plus"]
            try:
                subprocess.run(cmd2, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                self.jl.info("Vulkan 8x (4x+2x) completed")
            finally:
                if os.path.exists(temp_output):
                    os.remove(temp_output)
        else:
            cmd = [self.vulkan_path, "-i", input_path, "-o", output_path, "-s", str(scale), "-n", "realesrgan-x4plus"]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.jl.info("Vulkan %sx completed", scale)

    def _compute_sharpness(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _save_benchmark(self, input_path, output_img, output_path, params):
        bench_dir = os.path.join(os.path.dirname(self.models_dir), "benchmark")
        os.makedirs(bench_dir, exist_ok=True)

        job_id = os.path.basename(output_path).split("_")[0]
        base = os.path.splitext(os.path.basename(output_path))[0]
        now = datetime.datetime.now().isoformat(timespec="seconds")

        before_img = cv2.imread(input_path)
        if before_img is None:
            return

        input_sharp = self._compute_sharpness(before_img)
        output_sharp = self._compute_sharpness(output_img)

        h_in, w_in = before_img.shape[:2]
        h_out, w_out = output_img.shape[:2]
        in_size_kb = os.path.getsize(input_path) / 1024

        out_ext = params.get("output_format", "png")
        out_path_tmp = os.path.join(bench_dir, f"{base}_output.{out_ext}")
        if out_ext in ("jpeg", "jpg"):
            cv2.imwrite(out_path_tmp, output_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        elif out_ext == "webp":
            cv2.imwrite(out_path_tmp, output_img, [int(cv2.IMWRITE_WEBP_QUALITY), 90])
        else:
            cv2.imwrite(out_path_tmp, output_img)
        out_size_kb = os.path.getsize(out_path_tmp) / 1024

        csv_path = os.path.join(bench_dir, "benchmark.csv")
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow([
                    "job_id", "timestamp", "filename",
                    "scale", "face_enhance", "face_strength", "conservative", "face_enhancer_type",
                    "in_w", "in_h", "out_w", "out_h",
                    "in_size_kb", "out_size_kb",
                    "input_sharpness", "output_sharpness",
                    "format"
                ])
            w.writerow([
                job_id, now, os.path.basename(input_path),
                params.get("scale", 4), params.get("face_enhance", False),
                params.get("face_strength", 0.15), params.get("conservative", False),
                params.get("face_enhancer_type", "codeformer"),
                w_in, h_in, w_out, h_out,
                round(in_size_kb, 1), round(out_size_kb, 1),
                round(input_sharp, 2), round(output_sharp, 2),
                out_ext
            ])

        self.jl.info("Benchmark saved to %s (in=%d×%d → out=%d×%d, sharpness %.1f→%.1f)",
                      csv_path, w_in, h_in, w_out, h_out, input_sharp, output_sharp)

    def _enhance_faces_region_only(self, img, face_strength=0.15, conf_threshold=0.8, padding_ratio=0.5, enhancer_type='gfpgan'):
        self._init_face_detector()
        use_codeformer = enhancer_type == 'codeformer'

        if use_codeformer:
            self._init_codeformer_enhancer()
        else:
            self._init_face_enhancer()

        h, w = img.shape[:2]

        with torch.no_grad():
            dets = self.face_detector.detect_faces(
                np.ascontiguousarray(img[:, :, ::-1]),
                conf_threshold=conf_threshold
            )

        if dets is None or len(dets) == 0:
            self.jl.info("No faces detected by RetinaFace")
            return img

        self.jl.info("RetinaFace detected %d face(s)", len(dets))
        result = img.copy()
        faces_enhanced = 0

        for i, det in enumerate(dets):
            x1, y1, x2, y2 = map(int, det[:4])
            conf = float(det[4])
            fw, fh = x2 - x1, y2 - y1
            if fw <= 0 or fh <= 0:
                continue
            px, py = int(fw * padding_ratio), int(fh * padding_ratio)
            x1, y1 = max(0, x1 - px), max(0, y1 - py)
            x2, y2 = min(w, x2 + px), min(h, y2 + py)

            crop = img[y1:y2, x1:x2].copy()
            self.jl.debug("  Face %d (conf=%.2f): crop %d×%d at (%d,%d)–(%d,%d)",
                          i, conf, crop.shape[1], crop.shape[0], x1, y1, x2, y2)

            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

            # Pre-upscale small face crops so the enhancer gets enough pixels
            # for fine detail (eyes, beard). Model was trained at 512×512.
            crop_h, crop_w = crop.shape[:2]
            min_dim = min(crop_h, crop_w)
            upscale_scale = 1.0
            if min_dim < 512 and use_codeformer:
                upscale_scale = 512.0 / min_dim
                new_w = int(crop_w * upscale_scale)
                new_h = int(crop_h * upscale_scale)
                crop_rgb = cv2.resize(crop_rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
                self.jl.debug("  Face %d: pre-upscaled crop %dx%d -> %dx%d",
                              i, crop_w, crop_h, new_w, new_h)

            if use_codeformer:
                # CodeFormer at w=0.5 (balanced SFT fusion). We always run at the same
                # internal strength then manually blend with the original crop to control
                # identity preservation — matching the GFPGAN manual blend approach.
                _, _, restored_rgb = self.codeformer_enhancer.enhance(
                    crop_rgb, has_aligned=False, only_center_face=False,
                    # Higher w drives stronger SFT fusion — better eye sharpness and beard
                # texture. The manual blend at face_strength still preserves identity.
                paste_back=True, weight=0.85
                )
            else:
                # GFPGAN: paste_back at 100% then manually blend with the original crop.
                _, _, restored_rgb = self.face_enhancer.enhance(
                    crop_rgb, has_aligned=False, only_center_face=False,
                    paste_back=True
                )

            if restored_rgb is None:
                self.jl.debug("  Face %d: enhance returned None — skipped", i)
                continue

            if upscale_scale > 1.0:
                orig_size = (crop.shape[1], crop.shape[0])
                restored_rgb = cv2.resize(restored_rgb, orig_size, interpolation=cv2.INTER_LANCZOS4)
            restored_bgr = cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2BGR)

            # Region-aware blend: boost eyes and beard above base face_strength.
            # The face bounding box sits at (px, py) within the padded crop
            # (when not clipped by image edge), so we use fw/fh to place
            # eyes/beard at real face-proportional positions.
            h_c, w_c = crop.shape[:2]
            weight = np.full((h_c, w_c), face_strength, dtype=np.float32)
            face_size = min(fw, fh)

            # Eye Gaussians: ~32% down the face, at 23% and 77% across the face
            eye_y = int(py + fh * 0.32)
            eye_lx = int(px + fw * 0.23)
            eye_rx = int(px + fw * 0.77)
            eye_sigma = max(3.0, face_size * 0.03)
            y_grid, x_grid = np.mgrid[:h_c, :w_c]
            for ex, ey in [(eye_lx, eye_y), (eye_rx, eye_y)]:
                if 0 <= ex < w_c and 0 <= ey < h_c:
                    g = np.exp(-((x_grid - ex) ** 2 + (y_grid - ey) ** 2) / (2 * eye_sigma ** 2))
                    weight = np.maximum(weight, g * np.clip(face_strength * 4.0, 0, 0.7))

            # Beard boost: lower 45% of the face (roughly 55-95% down the face)
            by0 = int(py + fh * 0.55)
            by1 = min(h_c, int(py + fh * 0.92))
            bx0 = int(px + fw * 0.08)
            bx1 = min(w_c, int(px + fw * 0.92))
            if by1 > by0 and bx1 > bx0:
                beard_grid = np.zeros((h_c, w_c), dtype=np.float32)
                beard_grid[by0:by1, bx0:bx1] = 1.0
                beard_grid = cv2.GaussianBlur(beard_grid, (0, 0), max(h_c, w_c) * 0.04)
                weight = np.maximum(weight, beard_grid * np.clip(face_strength * 2.5, 0, 0.5))

            weight = weight[:, :, None]
            enhanced_bgr = (weight * restored_bgr + (1 - weight) * crop).astype(np.uint8)

            # Eye refinement: extract each eye, apply unsharp masking for clarity,
            # then feathered paste back into the enhanced crop.
            eye_ksize = max(3, (face_size // 30) | 1)
            if eye_ksize % 2 == 0:
                eye_ksize += 1
            eye_sharpen = np.clip(face_strength * 3.5, 0.3, 0.8)
            for ex, ey in [(eye_lx, eye_y), (eye_rx, eye_y)]:
                if not (0 <= ex < w_c and 0 <= ey < h_c):
                    continue
                # Patch dimensions: 35% face width × 22% face height centered on eye
                epw = max(8, int(fw * 0.175))
                eph = max(8, int(fh * 0.04))
                ex1 = max(0, ex - epw)
                ex2 = min(w_c, ex + epw)
                ey1 = max(0, ey - eph)
                ey2 = min(h_c, ey + eph)
                if ex2 - ex1 < 8 or ey2 - ey1 < 8:
                    continue
                eye_patch = enhanced_bgr[ey1:ey2, ex1:ex2].copy()

                # CLAHE on L channel for iris texture and sclera clarity
                eye_lab = cv2.cvtColor(eye_patch, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(eye_lab)
                clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
                l_eq = clahe.apply(l)
                eye_lab = cv2.merge([l_eq, a, b])
                eye_enhanced = cv2.cvtColor(eye_lab, cv2.COLOR_LAB2BGR)

                # Blend CLAHE result at moderate strength
                eye_clahe_strength = np.clip(face_strength * 1.5, 0.15, 0.5)
                eye_enhanced = cv2.addWeighted(eye_patch, 1.0 - eye_clahe_strength, eye_enhanced, eye_clahe_strength, 0)

                # Unsharp mask for edge clarity
                blur = cv2.GaussianBlur(eye_enhanced, (eye_ksize, eye_ksize), 0)
                eye_enhanced = cv2.addWeighted(eye_enhanced, 1.0 + eye_sharpen, blur, -eye_sharpen, 0)
                eye_enhanced = np.clip(eye_enhanced, 0, 255).astype(np.uint8)
                # Feathered blend
                ph, pw = eye_patch.shape[:2]
                inner_x, inner_y = max(1, pw // 5), max(1, ph // 5)
                em = np.zeros((ph, pw), dtype=np.float32)
                em[inner_y:ph - inner_y, inner_x:pw - inner_x] = 1.0
                ek = max(3, (min(ph, pw) // 6) | 1)
                if ek % 2 == 0:
                    ek += 1
                em = cv2.GaussianBlur(em, (ek, ek), ek // 3)
                em = np.clip(em, 0, 1)[:, :, None]
                enhanced_bgr[ey1:ey2, ex1:ex2] = (em * eye_enhanced + (1 - em) * enhanced_bgr[ey1:ey2, ex1:ex2]).astype(np.uint8)
            self.jl.debug("  Face %d: eye enhanced (clahe=%.2f, sharpen=%.2f, ksize=%d)", i, eye_clahe_strength, eye_sharpen, eye_ksize)

            # Feathered paste-back onto the full image
            inner = max(1, int(min(fw, fh) * 0.15))
            mask = np.zeros((h_c, w_c), dtype=np.float32)
            y_inner = min(inner, h_c // 2)
            x_inner = min(inner, w_c // 2)
            mask[y_inner:h_c - y_inner, x_inner:w_c - x_inner] = 1.0
            k = max(3, (min(h_c, w_c) // 10) | 1)
            if k % 2 == 0:
                k += 1
            mask = cv2.GaussianBlur(mask, (k, k), k // 3)
            mask = np.clip(mask, 0, 1)[:, :, None]

            result[y1:y2, x1:x2] = (mask * enhanced_bgr + (1 - mask) * result[y1:y2, x1:x2]).astype(np.uint8)
            faces_enhanced += 1

        self.jl.info("Face region enhancement: %d/%d faces processed (%s)", faces_enhanced, len(dets), enhancer_type)
        return result

    def enhance(self, input_path, output_path, scale=4, face_enhance=False,
                output_format="png", progress_callback=None, face_strength=0.15,
                conservative=False, benchmark=False, face_enhancer_type='codeformer',
                cancel_check=None):
        self.jl.info("enhance() called | scale=%sx | face=%s | strength=%s | format=%s | conservative=%s | benchmark=%s | enhancer=%s",
                     scale, face_enhance, face_strength, output_format, conservative, benchmark, face_enhancer_type)

        if cancel_check and cancel_check():
            raise JobCancelledError()

        if progress_callback:
            progress_callback(5, "Reading input image...")

        out_img = None

        def _check_cancel():
            if cancel_check and cancel_check():
                raise JobCancelledError()

        # --- Vulkan path ---
        if self.use_vulkan:
            try:
                if progress_callback:
                    progress_callback(20, f"Upscaling image ({scale}x) using Vulkan GPU...")
                _check_cancel()
                self._enhance_vulkan(input_path, output_path, scale)
                out_img = cv2.imread(output_path)
                if out_img is None:
                    raise ValueError("Vulkan output image could not be read")
                self.jl.info("Vulkan upscale succeeded, image shape=%s", out_img.shape)
            except JobCancelledError:
                raise
            except Exception as e:
                self.jl.warning("Vulkan upscaling failed (%s), falling back to PyTorch", e)
                self.use_vulkan = False

        # --- PyTorch path ---
        if not self.use_vulkan:
            self.jl.info("Using PyTorch upscale path")
            _check_cancel()
            img = cv2.imread(input_path)
            if img is None:
                raise ValueError(f"Could not decode image at {input_path}")
            self.jl.info("Input image shape=%s", img.shape)

            h, w = img.shape[:2]
            if (w * scale > 16000) or (h * scale > 16000):
                raise ValueError(f"Output resolution ({w*scale}x{h*scale}) exceeds 16000px limit")

            if scale == 2:
                _check_cancel()
                self._init_upsampler(2, conservative=conservative)
                if progress_callback:
                    progress_callback(20, "Upscaling image (2x)...")
                _check_cancel()
                out_img, _ = self.upsampler_x2.enhance(img, outscale=2)
                self.jl.info("PyTorch 2x upscale done, output shape=%s", out_img.shape)

            elif scale == 4:
                _check_cancel()
                self._init_upsampler(4, conservative=conservative)
                if progress_callback:
                    progress_callback(20, "Upscaling image (4x)...")
                _check_cancel()
                out_img, _ = self.upsampler_x4.enhance(img, outscale=4)
                self.jl.info("PyTorch 4x upscale done, output shape=%s", out_img.shape)

            elif scale == 8:
                _check_cancel()
                self._init_upsampler(4, conservative=conservative)
                if progress_callback:
                    progress_callback(15, "Upscaling image (Pass 1 - 4x)...")
                _check_cancel()
                inter_img, _ = self.upsampler_x4.enhance(img, outscale=4)
                self.jl.info("Pass 1 (4x) done, intermediate shape=%s", inter_img.shape)

                _check_cancel()
                self._init_upsampler(2, conservative=conservative)
                if progress_callback:
                    progress_callback(45, "Upscaling image (Pass 2 - 2x)...")
                _check_cancel()
                out_img, _ = self.upsampler_x2.enhance(inter_img, outscale=2)
                self.jl.info("Pass 2 (2x) done, output shape=%s", out_img.shape)
            else:
                out_img = img.copy()

        # --- Face enhancement (region-only) ---
        if face_enhance:
            _check_cancel()
            effective_strength = min(face_strength, 0.05) if conservative else face_strength
            self.jl.info("Applying region-only face enhancement (strength=%s, enhancer=%s)…", effective_strength, face_enhancer_type)
            if progress_callback:
                progress_callback(70, "Detecting and restoring face regions...")
            out_img = self._enhance_faces_region_only(
                out_img, face_strength=effective_strength,
                conf_threshold=0.8, padding_ratio=0.5,
                enhancer_type=face_enhancer_type
            )

        _check_cancel()

        # --- Save ---
        if progress_callback:
            progress_callback(90, "Saving final file...")

        target_ext = output_format.lower()
        if target_ext not in ["png", "jpeg", "jpg", "webp"]:
            target_ext = "png"

        if target_ext in ("jpeg", "jpg"):
            cv2.imwrite(output_path, out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        elif target_ext == "webp":
            cv2.imwrite(output_path, out_img, [int(cv2.IMWRITE_WEBP_QUALITY), 90])
        else:
            cv2.imwrite(output_path, out_img)

        self.jl.info("Saved output to %s (%s)", output_path, target_ext)

        # --- Benchmark ---
        if benchmark:
            params = {
                "scale": scale, "face_enhance": face_enhance,
                "face_strength": face_strength, "conservative": conservative,
                "output_format": output_format, "face_enhancer_type": face_enhancer_type
            }
            self._save_benchmark(input_path, out_img, output_path, params)

        if progress_callback:
            progress_callback(100, "Done!")

        return output_path
