import pygame
import imutils
import numpy as np
import requests
from scipy.spatial import distance as dist
from imutils import face_utils
import time
import dlib
import cv2, os, sys
import collections
import random
import face_recognition
import pickle
import math
import threading
import tflite_runtime.interpreter as tflite

################## PHAN DINH NGHIA CLASS, FUNCTION #######################


# Class dinh nghia vi tri 2 mat con nguoi
class FacialLandMarksPosition:
    left_eye_start_index, left_eye_end_index = face_utils.FACIAL_LANDMARKS_IDXS[
        "left_eye"
    ]
    right_eye_start_index, right_eye_end_index = face_utils.FACIAL_LANDMARKS_IDXS[
        "right_eye"
    ]


# Ham du doan mat dong hay mo
def predict_eye_state(interpreter, input_details, output_details, image):
    # Resize anh ve 20x10
    image = cv2.resize(image, (20, 10))
    image = image.astype(dtype=np.float32)

    # Chuyen thanh tensor
    image_batch = np.reshape(image, (1, 10, 20, 1))

    # Tien xu ly (theo MobileNet: chuan hoa ve khoang [-1, 1])
    image_batch = (image_batch / 127.5) - 1.0

    # Dat tensor dau vao
    interpreter.set_tensor(input_details[0]["index"], image_batch)

    # Chay du doan
    interpreter.invoke()

    # Lay ket qua dau ra
    output_data = interpreter.get_tensor(output_details[0]["index"])
    return np.argmax(output_data[0])


################ CHUONG TRINH CHINH ##############################

# Load model dlib de phat hien cac diem tren mat nguoi - lansmark
facial_landmarks_predictor = "68_face_landmarks_predictor.dat"
predictor = dlib.shape_predictor(facial_landmarks_predictor)

# Tai mo hinh TFLite
interpreter = tflite.Interpreter(model_path="eye_state.tflite")
interpreter.allocate_tensors()

# Lay thong tin dau vao va dau ra
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Khoi tao pygame va tai am thanh
pygame.init()
alarm_sound = pygame.mixer.Sound("nhac.mp3")  # Đã sửa từ nhac.mp3q

# Lay anh tu Webcam
cap = cv2.VideoCapture(0)
scale = 0.5
countClose = 0
currState = 0
alarmThreshold = 5
sleepThreshold = 10  # Thêm ngưỡng cho thời gian mắt đóng (số khung hình)

# Biến theo dõi trạng thái âm thanh
is_alarm_playing = False  # Biến này theo dõi trạng thái âm thanh (đang phát hay không)

while True:
    c = time.time()
    # Doc anh tu webcam va chuyen thanh RGB
    ret, frame = cap.read()
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Resize anh con 50% kich thuoc goc
    original_height, original_width = image.shape[:2]
    resized_image = cv2.resize(image, (0, 0), fx=scale, fy=scale)

    # Chuyen sang he mau LAB de lay thanh lan Lightness
    lab = cv2.cvtColor(resized_image, cv2.COLOR_BGR2LAB)
    l, _, _ = cv2.split(lab)
    resized_height, resized_width = l.shape[:2]
    height_ratio, width_ratio = (
        original_height / resized_height,
        original_width / resized_width,
    )

    # Tim kiem khuon mat bang HOG
    face_locations = face_recognition.face_locations(l, model="hog")

    # Neu tim thay it nhat 1 khuon mat
    if len(face_locations):
        # Lay vi tri khuon mat
        top, right, bottom, left = face_locations[0]
        x1, y1, x2, y2 = left, top, right, bottom
        x1 = int(x1 * width_ratio)
        y1 = int(y1 * height_ratio)
        x2 = int(x2 * width_ratio)
        y2 = int(y2 * height_ratio)

        # Trich xuat vi tri 2 mat
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        shape = predictor(gray, dlib.rectangle(x1, y1, x2, y2))
        face_landmarks = face_utils.shape_to_np(shape)

        left_eye_indices = face_landmarks[
            FacialLandMarksPosition.left_eye_start_index : FacialLandMarksPosition.left_eye_end_index
        ]

        (x, y, w, h) = cv2.boundingRect(np.array([left_eye_indices]))
        left_eye = gray[y : y + h, x : x + w]

        right_eye_indices = face_landmarks[
            FacialLandMarksPosition.right_eye_start_index : FacialLandMarksPosition.right_eye_end_index
        ]

        (x, y, w, h) = cv2.boundingRect(np.array([right_eye_indices]))
        right_eye = gray[y : y + h, x : x + w]

        # Dung TFLite de xem tung mat la MO hay DONG
        left_eye_open = (
            "yes"
            if predict_eye_state(
                interpreter, input_details, output_details, image=left_eye
            )
            else "no"
        )
        right_eye_open = (
            "yes"
            if predict_eye_state(
                interpreter, input_details, output_details, image=right_eye
            )
            else "no"
        )

        print(
            "left eye open: {0}    right eye open: {1}".format(
                left_eye_open, right_eye_open
            )
        )

        # Neu 2 mat mo thi hien thi mau xanh con khong thi mau do
        if left_eye_open == "yes" and right_eye_open == "yes":
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            currState = 0
            countClose = 0

            # Nếu mắt mở, dừng âm thanh cảnh báo
            if is_alarm_playing:
                alarm_sound.stop()  # Dừng âm thanh
                is_alarm_playing = False  # Cập nhật trạng thái âm thanh

        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            currState = 1
            countClose += 1

            # Nếu mắt đóng liên tục quá ngưỡng, phát âm thanh cảnh báo
            if countClose > sleepThreshold and not is_alarm_playing:
                cv2.putText(
                    frame,
                    "Sleep detected! Alarm!",
                    (100, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    lineType=cv2.LINE_AA,
                )
                alarm_sound.play()  # Phát âm thanh cảnh báo khi buồn ngủ
                is_alarm_playing = True  # Cập nhật trạng thái âm thanh là đang phát

    frame = cv2.flip(frame, 1)
    cv2.imshow("Sleep Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# When everything done, release the capture
cap.release()
cv2.destroyAllWindows()
pygame.quit()  # Đảm bảo đóng pygame khi kết thúc
