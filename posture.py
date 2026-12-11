import cv2
import numpy as np
import mediapipe as mp
import os
import tempfile
from PIL import Image, ImageOps

# Placeholder thresholds (degrees). Confirm with your guide / literature.
MILD_T = 3.0
SIG_T = 6.0


def load_image(file_or_path, max_side=1024):
    """Preprocess: EXIF fix, RGB, resize keeping aspect ratio."""
    img = Image.open(file_or_path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = max_side / max(w, h)
    img = img.resize((int(w * s), int(h * s)))
    return np.array(img)


MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")
MODEL_PATH = os.path.join(tempfile.gettempdir(), "pose_landmarker_heavy.task")


def _landmarks(rgb):
    """Return list of 33 landmarks (x, y, visibility) or None.
    Uses legacy mp.solutions if present, else the new Tasks API."""
    if hasattr(mp, "solutions"):
        with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2) as pose:
            res = pose.process(rgb)
        if not res.pose_landmarks:
            return None
        return [(l.x, l.y, l.visibility) for l in res.pose_landmarks.landmark]

    import os, urllib.request
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)  # one-time download
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH))
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = lm.detect(mp_img)
    if not res.pose_landmarks:
        return None
    return [(l.x, l.y, l.visibility) for l in res.pose_landmarks[0]]


def get_keypoints(rgb):
    h, w = rgb.shape[:2]
    lm = _landmarks(rgb)
    if lm is None:
        return None

    def pt(i):
        x, y, v = lm[i]
        return np.array([x * w, y * h]), v

    # MediaPipe indices: 23/24 hip, 25/26 knee, 27/28 ankle (left/right)
    return {
        "R": [pt(24), pt(26), pt(28)],
        "L": [pt(23), pt(25), pt(27)],
    }


def angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def classify(dev):
    if dev < MILD_T:
        return "Normal", (0, 200, 0), "green"
    if dev < SIG_T:
        return "Mild deviation", (0, 200, 255), "yellow"
    return "Significant deviation", (0, 0, 255), "red"


def analyse(kp, view="front"):
    out = {}
    for side in ("R", "L"):
        (hip, v1), (knee, v2), (ankle, v3) = kp[side]
        if min(v1, v2, v3) < 0.5:
            out[side] = None
            continue
        a = angle(hip, knee, ankle)
        dev = 180 - a
        info = {"angle": round(a, 1), "deviation": round(dev, 1)}
        if view == "front":
            axis = ankle - hip
            off = knee[0] - (hip[0] + axis[0] * (knee[1] - hip[1]) / axis[1])
            lateral_is_left = side == "R"
            lateral = (off < 0) if lateral_is_left else (off > 0)
            info["type"] = "Varus" if lateral else "Valgus"
        else:
            info["type"] = "Flexion" if a < 170 else "Straight/Hyperextension"
        label, _, colour = classify(dev)
        info["risk"] = label
        info["colour"] = colour
        # A screening indicator scaled to the configured significant-deviation
        # threshold; this is not a probability or clinical risk estimate.
        info["risk_score"] = round(min(100.0, max(0.0, dev / SIG_T * 100.0)))
        out[side] = info
    return out


def annotate(rgb, kp, results, view="front"):
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for side in ("R", "L"):
        if results[side] is None:
            continue
        pts = [p[0].astype(int) for p in kp[side]]
        _, color, _ = classify(results[side]["deviation"])
        # Keep the photo free of text: labels over the subject collide when the
        # legs are close together. Measurements are shown in the results UI.
        for start, end in ((pts[0], pts[1]), (pts[1], pts[2])):
            cv2.line(img, tuple(start), tuple(end), (255, 255, 255), 7, cv2.LINE_AA)
            cv2.line(img, tuple(start), tuple(end), color, 3, cv2.LINE_AA)
        for p in pts:
            point = tuple(int(x) for x in p)
            cv2.circle(img, point, 8, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, point, 5, (220, 105, 20), -1, cv2.LINE_AA)
        # Put the angle in a compact, opaque tag beside the knee. Keep the
        # anatomical right/left labels on opposite sides to avoid collisions.
        text = f'{side} {results[side]["angle"]:.1f} deg'
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thickness = 0.46, 1
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        pad = 5
        if view == "side":
            x = int(pts[1][0] - tw / 2)
            y = int(pts[1][1] - 20 if side == "R" else pts[1][1] + 24)
        else:
            x = int(pts[1][0] - tw - 13 if side == "R" else pts[1][0] + 13)
            y = int(pts[1][1] + th / 2)
        x = max(2, min(x, img.shape[1] - tw - pad * 2 - 2))
        y = max(th + pad + 2, min(y, img.shape[0] - baseline - pad - 2))
        cv2.rectangle(img, (x, y - th - pad), (x + tw + 2 * pad, y + baseline + pad),
                      (22, 73, 151), -1, cv2.LINE_AA)
        cv2.putText(img, text, (x + pad, y), font, scale, (255, 255, 255),
                    thickness, cv2.LINE_AA)
    return img


def process(file, view="front"):
    rgb = load_image(file)
    kp = get_keypoints(rgb)
    if kp is None:
        return None, "Pose detect nahi hua. Poora body dikhne wali photo upload karo."
    res = analyse(kp, view)
    if res["R"] is None and res["L"] is None:
        return None, "Hip/knee/ankle clearly visible nahi hain. Dobara photo lo."
    result = {"results": res}
    if res["R"] and res["L"]:
        result["asymmetry"] = round(abs(res["R"]["deviation"] - res["L"]["deviation"]), 1)
    return (annotate(rgb, kp, res, view), result), None
