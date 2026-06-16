import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


FOREHEAD = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
            361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
            176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
            162, 21, 54, 103, 67, 109]

JAWLINE  = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378,
            379, 365, 397, 288, 361, 323, 454, 356, 389, 251,
            284, 332, 297, 338, 10, 109, 67, 103, 54, 21, 162,
            127, 234, 93, 132, 58]

LEFT_CHEEK  = [116, 123, 147, 213, 192, 214, 212, 216, 206, 203,
               36,  31,  228, 229, 230, 231, 232, 233, 244, 245]
RIGHT_CHEEK = [345, 352, 376, 433, 416, 434, 432, 436, 426, 423,
               266, 261, 448, 449, 450, 451, 452, 453, 464, 465]

LEFT_EAR_REGION  = [234, 93,  132,  58, 172, 136, 150, 149]
RIGHT_EAR_REGION = [454, 323, 361, 288, 397, 365, 379, 378]

C = {
    "face":      (200, 200, 200),
    "forehead":  (0,   200, 255),
    "jawline":   (0,   255, 100),
    "left_eye":  (255, 140,   0),
    "right_eye": (255, 140,   0),
    "mouth":     (50,   80, 255),
    "left_ear":  (180,   0, 255),
    "right_ear": (180,   0, 255),
    "eyebrow":   (0,   220, 180),
    "cheek":     (255,  50, 150),
    "iris":      (0,   255, 255),
}

LEGEND = [
    ("Forehead",  "forehead"),
    ("Jawline",   "jawline"),
    ("Eyes",      "left_eye"),
    ("Eyebrows",  "eyebrow"),
    ("Mouth",     "mouth"),
    ("Ears",      "left_ear"),
    ("Cheeks",    "cheek"),
    ("Iris",      "iris"),
    ("Face oval", "face"),
]


def px(lms, idx, w, h):
    lm = lms.landmark[idx]
    return int(lm.x * w), int(lm.y * h)

def draw_poly(frame, lms, indices, w, h, color, thickness=2):
    pts = np.array([px(lms, i, w, h) for i in indices], dtype=np.int32)
    cv2.polylines(frame, [pts], isClosed=True,
                  color=color, thickness=thickness, lineType=cv2.LINE_AA)

def draw_mp_contour(frame, lms, connection_set, w, h, color, thickness=2):
    """Draw a MediaPipe built-in connection set with a custom color."""
    for (i, j) in connection_set:
        cv2.line(frame, px(lms, i, w, h), px(lms, j, w, h),
                 color, thickness, lineType=cv2.LINE_AA)

def put_label(frame, text, lms, idx, w, h, color):
    x, y = px(lms, idx, w, h)
    cv2.putText(frame, text, (x + 6, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

def draw_legend(frame):
    for i, (label, key) in enumerate(LEGEND):
        y = 18 + i * 22
        cv2.rectangle(frame, (10, y - 8), (22, y + 4), C[key], -1)
        cv2.putText(frame, label, (28, y + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, C[key], 1, cv2.LINE_AA)


def annotate_face(frame, face_lms):
    h, w = frame.shape[:2]

    mp_drawing.draw_landmarks(
        frame, face_lms,
        mp_face_mesh.FACEMESH_TESSELATION,
        landmark_drawing_spec=None,
        connection_drawing_spec=mp_drawing_styles
            .get_default_face_mesh_tesselation_style()
    )

    draw_mp_contour(frame, face_lms,
                    mp_face_mesh.FACEMESH_FACE_OVAL,
                    w, h, C["face"], thickness=2)

    draw_mp_contour(frame, face_lms,
                    mp_face_mesh.FACEMESH_LEFT_EYE,
                    w, h, C["left_eye"])
    draw_mp_contour(frame, face_lms,
                    mp_face_mesh.FACEMESH_RIGHT_EYE,
                    w, h, C["right_eye"])
    put_label(frame, "L Eye", face_lms,  33, w, h, C["left_eye"])
    put_label(frame, "R Eye", face_lms, 263, w, h, C["right_eye"])

    draw_mp_contour(frame, face_lms,
                    mp_face_mesh.FACEMESH_LEFT_EYEBROW,
                    w, h, C["eyebrow"])
    draw_mp_contour(frame, face_lms,
                    mp_face_mesh.FACEMESH_RIGHT_EYEBROW,
                    w, h, C["eyebrow"])
    put_label(frame, "L Brow", face_lms,  70, w, h, C["eyebrow"])
    put_label(frame, "R Brow", face_lms, 300, w, h, C["eyebrow"])

    draw_mp_contour(frame, face_lms,
                    mp_face_mesh.FACEMESH_LIPS,
                    w, h, C["mouth"])
    put_label(frame, "Mouth", face_lms, 13, w, h, C["mouth"])

    draw_mp_contour(frame, face_lms,
                    mp_face_mesh.FACEMESH_LEFT_IRIS,
                    w, h, C["iris"])
    draw_mp_contour(frame, face_lms,
                    mp_face_mesh.FACEMESH_RIGHT_IRIS,
                    w, h, C["iris"])


    draw_poly(frame, face_lms, FOREHEAD, w, h, C["forehead"])
    put_label(frame, "Forehead", face_lms, 10, w, h, C["forehead"])

    draw_poly(frame, face_lms, JAWLINE, w, h, C["jawline"])
    put_label(frame, "Jawline", face_lms, 152, w, h, C["jawline"])

    draw_poly(frame, face_lms, LEFT_CHEEK,  w, h, C["cheek"])
    draw_poly(frame, face_lms, RIGHT_CHEEK, w, h, C["cheek"])
    put_label(frame, "L Cheek", face_lms, 116, w, h, C["cheek"])
    put_label(frame, "R Cheek", face_lms, 345, w, h, C["cheek"])

    draw_poly(frame, face_lms, LEFT_EAR_REGION,  w, h, C["left_ear"])
    draw_poly(frame, face_lms, RIGHT_EAR_REGION, w, h, C["right_ear"])
    put_label(frame, "L Ear", face_lms, 234, w, h, C["left_ear"])
    put_label(frame, "R Ear", face_lms, 454, w, h, C["right_ear"])



IMAGE_FILES = []   #

with mp_face_mesh.FaceMesh(
        max_num_faces=5,
        refine_landmarks=True,          # needed for IRIS contours
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as face_mesh:

    for idx, file in enumerate(IMAGE_FILES):
        image = cv2.imread(file)
        if image is None:
            print(f"Could not read {file}")
            continue

        results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not results.multi_face_landmarks:
            print(f"No face detected in {file}")
            continue

        annotated = image.copy()
        for face_lms in results.multi_face_landmarks:
            annotate_face(annotated, face_lms)
        draw_legend(annotated)

        out_path = f"/tmp/annotated_facemesh_{idx}.png"
        cv2.imwrite(out_path, annotated)
        print(f"Saved: {out_path}")


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

with mp_face_mesh.FaceMesh(
        max_num_faces=2,
        refine_landmarks=True,          # needed for IRIS contours
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as face_mesh:

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        image.flags.writeable = False
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        image.flags.writeable = True
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if results.multi_face_landmarks:
            for face_lms in results.multi_face_landmarks:
                annotate_face(image, face_lms)

        draw_legend(image)

        cv2.imshow('FaceMesh – Region Detection', cv2.flip(image, 1))
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()