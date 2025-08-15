import cv2
import numpy as np

try:
    from pygame import mixer
except ModuleNotFoundError:
    mixer = None

import cv2.face

# === Model paths ===
MODEL_PATH = './model/res10_300x300_ssd_iter_140000.caffemodel'
CONFIG_PATH = './model/deploy.prototxt'
LBF_MODEL = './model/lbfmodel.yaml'

# === Load models ===
net = cv2.dnn.readNetFromCaffe(CONFIG_PATH, MODEL_PATH)
landmarkDetector = cv2.face.createFacemarkLBF()
landmarkDetector.loadModel(LBF_MODEL)

# === Blink counter and state ===
cap = cv2.VideoCapture(0)
state_prev = state_curr = 'open'
BLINK = 0

# === Realtime plotting class ===
class Plotter:
    def __init__(self, plot_width, plot_height, sample_buffer=200, scale_value=1):
        self.scale_value = scale_value
        self.width = plot_width
        self.height = plot_height
        self.sample_buffer = sample_buffer
        self.margin_l, self.margin_r, self.margin_u, self.margin_d = 50, 50, 50, 50
        self.plot_canvas = np.ones((self.height, self.width, 3), dtype=np.uint8) * 255
        self.plots = {}

    def plot(self, val, label='plot'):
        if label not in self.plots:
            self.plots[label] = []
        self.plots[label].append(round(val, 2))
        if len(self.plots[label]) > self.sample_buffer:
            self.plots[label].pop(0)
        self.show_plot(label)

    def show_plot(self, label):
        self.plot_canvas[:] = 0
        scale_h = 8 * self.scale_value * (self.height - self.margin_d - self.margin_u) / self.height
        for j in range(len(self.plots[label]) - 1):
            x1 = j + self.margin_l
            y1 = int((self.height - self.margin_d - self.margin_u) + self.margin_u - self.plots[label][j] * scale_h)
            x2 = x1 + 1
            y2 = int((self.height - self.margin_d - self.margin_u) + self.margin_u - self.plots[label][j + 1] * scale_h)
            cv2.line(self.plot_canvas, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.rectangle(self.plot_canvas, (self.margin_l, self.margin_u),
                      (self.width - self.margin_r, self.height - self.margin_d), (255, 255, 255), 1)
        cv2.putText(self.plot_canvas, f"{label}: {self.plots[label][-1]}",
                    (int(self.width/2 - 50), self.height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.imshow(label, self.plot_canvas)

# === Utilities ===
def detect_faces(image, net, detection_threshold=0.7):
    blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), [104, 117, 123])
    net.setInput(blob)
    detections = net.forward()
    faces = []
    img_h, img_w = image.shape[:2]
    for detection in detections[0][0]:
        if detection[2] >= detection_threshold:
            left = int(detection[3] * img_w)
            top = int(detection[4] * img_h)
            right = int(detection[5] * img_w)
            bottom = int(detection[6] * img_h)
            faces.append((left, top, right - left, bottom - top))
    return np.array(faces).astype(int)

def get_primary_face(faces, frame_h, frame_w):
    largest = max(faces, key=lambda f: f[3] if f[0]>=0 and f[1]>=0 else 0, default=None)
    return largest

def get_eye_aspect_ratio(landmarks):
    def dist(a, b): return np.linalg.norm(a - b)
    leftEAR = (dist(landmarks[43], landmarks[47]) + dist(landmarks[44], landmarks[46])) / (2.0 * dist(landmarks[42], landmarks[45]))
    rightEAR = (dist(landmarks[37], landmarks[41]) + dist(landmarks[38], landmarks[40])) / (2.0 * dist(landmarks[36], landmarks[39]))
    return (leftEAR + rightEAR) / 2

def play_click():
    if mixer:
        mixer.init()
        sound = mixer.Sound('click.wav')
        sound.play()

# === Main loop ===
if __name__ == "__main__":
    frame_count = 0
    frame_calib = 30
    sum_ear = 0
    p = Plotter(800, 400, sample_buffer=200, scale_value=100)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Unable to read frame")
            break

        faces = detect_faces(frame, net, detection_threshold=.90)
        if len(faces) > 0:
            primary_face = get_primary_face(faces, *frame.shape[:2])
            if primary_face is not None:
                cv2.rectangle(frame, primary_face, (0, 255, 0), 3)
                retval, landmarksList = landmarkDetector.fit(frame, np.expand_dims(primary_face, 0))
                if retval and len(landmarksList) > 0 and len(landmarksList[0][0]) >= 48:
                    landmarks = landmarksList[0][0]
                    for i in range(36, 48):
                        cv2.circle(frame, tuple(landmarks[i].astype(int)), 2, (0, 255, 0), -1)

                    ear = get_eye_aspect_ratio(landmarks)

                    if frame_count < frame_calib:
                        frame_count += 1
                        sum_ear += ear
                    elif frame_count == frame_calib:
                        frame_count += 1
                        avg_ear = sum_ear / frame_count
                        HIGHER_TH = .90 * avg_ear
                        LOWER_TH = .70 * HIGHER_TH
                        print("SET EAR HIGH:", HIGHER_TH)
                        print("SET EAR LOW:", LOWER_TH)
                    else:
                        p.plot(ear, label='EAR')
                        if ear < LOWER_TH:
                            state_curr = 'closed'
                        elif ear > HIGHER_TH:
                            state_curr = 'open'

                        if state_prev == 'closed' and state_curr == 'open':
                            BLINK += 1
                            print("BLINK DETECTED\n")
                            play_click()

                        state_prev = state_curr

                        cv2.putText(frame, f"Blink Counter: {BLINK}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX,
                                    1.5, (0, 0, 255), 4, cv2.LINE_AA)

        cv2.imshow('Output', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("👋 Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()
