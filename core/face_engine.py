"""Deep-learning face detection and recognition: MTCNN (detection+alignment) + FaceNet (embeddings)."""
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1


class FaceEngine:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.mtcnn = MTCNN(keep_all=True, device=device, min_face_size=60)
        self.resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    def detect_primary_face(self, rgb_frame: np.ndarray, require_single=False):
        """Return (box, prob, pil_image) for the largest detected face, or (None, None, None)."""
        pil_img = Image.fromarray(rgb_frame)
        boxes, probs = self.mtcnn.detect(pil_img)
        if boxes is None:
            return None, None, None
        if require_single and sum(p is not None and p >= 0.90 for p in probs) != 1:
            return None, None, None
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        idx = int(np.argmax(areas))
        box, prob = boxes[idx], probs[idx]
        if prob is None or prob < 0.90:
            return None, None, None
        return box, float(prob), pil_img

    def get_embedding(self, pil_img: Image.Image, box: np.ndarray):
        """Return a unit-normalized 512-d embedding for the given box, or None."""
        boxes_arr = np.array([box])
        face_tensor = self.mtcnn.extract(pil_img, boxes_arr, None)
        if face_tensor is None:
            return None
        face_tensor = face_tensor.to(self.device)
        if face_tensor.ndim == 3:
            face_tensor = face_tensor.unsqueeze(0)
        with torch.no_grad():
            emb = self.resnet(face_tensor)
        emb = emb.cpu().numpy()[0]
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        return emb.astype(np.float32)

    @staticmethod
    def match(embedding: np.ndarray, enrolled: list, threshold: float):
        """Compare embedding against enrolled [(name, ref_embedding), ...] via cosine similarity."""
        best_name, best_sim = None, -1.0
        for name, ref_emb in enrolled:
            denom = (np.linalg.norm(embedding) * np.linalg.norm(ref_emb)) + 1e-8
            sim = float(np.dot(embedding, ref_emb) / denom)
            if sim > best_sim:
                best_sim, best_name = sim, name
        if best_sim >= threshold:
            return best_name, best_sim
        return None, best_sim
