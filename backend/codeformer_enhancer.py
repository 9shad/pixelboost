import os
import cv2
import torch
import numpy as np
from basicsr.utils.img_util import img2tensor, tensor2img
from basicsr.utils.download_util import load_file_from_url
from torchvision.transforms.functional import normalize
from backend.logger import get_logger

log = get_logger("codeformer")

class CodeFormerer:
    def __init__(self, model_path, device=None, upscale=1):
        self.upscale = upscale
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        from backend.archs.codeformer_arch import CodeFormer
        self.model = CodeFormer(dim_embd=512, n_head=8, n_layers=9, codebook_size=1024, latent_size=256)

        if model_path.startswith('https://'):
            model_path = load_file_from_url(url=model_path, model_dir=os.path.join(os.path.dirname(__file__), 'models'), progress=True, file_name=None)
        loadnet = torch.load(model_path, map_location='cpu')
        params = loadnet.get('params_ema', loadnet.get('params', loadnet))
        self.model.load_state_dict(params, strict=True)
        self.model.eval()
        self.model = self.model.to(self.device)
        log.info("CodeFormer model loaded from %s", os.path.basename(model_path))

        from facexlib.utils.face_restoration_helper import FaceRestoreHelper
        self.face_helper = FaceRestoreHelper(
            upscale, face_size=512, crop_ratio=(1, 1),
            det_model='retinaface_resnet50', save_ext='png',
            use_parse=True, device=self.device
        )

    @torch.no_grad()
    def enhance(self, img, has_aligned=False, only_center_face=False, paste_back=True, weight=0.5):
        self.face_helper.clean_all()

        if has_aligned:
            img = cv2.resize(img, (512, 512))
            self.face_helper.cropped_faces = [img]
        else:
            self.face_helper.read_image(img)
            self.face_helper.get_face_landmarks_5(only_center_face=only_center_face, eye_dist_threshold=5)
            self.face_helper.align_warp_face()

        for cropped_face in self.face_helper.cropped_faces:
            cropped_face_t = img2tensor(cropped_face / 255., bgr2rgb=True, float32=True)
            normalize(cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            cropped_face_t = cropped_face_t.unsqueeze(0).to(self.device)

            try:
                output, _, _ = self.model(cropped_face_t, w=weight, adain=True)
                restored_face = tensor2img(output.squeeze(0), rgb2bgr=True, min_max=(-1, 1))
            except RuntimeError as error:
                log.warning("CodeFormer inference failed: %s", error)
                restored_face = cropped_face

            restored_face = restored_face.astype('uint8')
            self.face_helper.add_restored_face(restored_face)

        if not has_aligned and paste_back:
            self.face_helper.get_inverse_affine(None)
            restored_img = self.face_helper.paste_faces_to_input_image(upsample_img=None)
            return self.face_helper.cropped_faces, self.face_helper.restored_faces, restored_img
        else:
            return self.face_helper.cropped_faces, self.face_helper.restored_faces, None
