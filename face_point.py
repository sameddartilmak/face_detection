import cv2 
import dlib
from picamera2 import Picamera2
from time import sleep

detector=dlib.get_frontal_face_detector()
model=dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")


picam=Picamera2()
picam.configure(picam.create_preview_configuration(main={"format":"RGB888","size":(500,350)}))
picam.start()
sleep(1)

while True:
    frame=picam.capture_array()
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    faces =detector(gray)

    for face in faces:
        points=model(gray,face)
        
        for i in range(0,68):
            x,y=(points.part(i).x,points.part(i).y)
            cv2.circle(frame,(x,y),5,(0,0,255),-1)

    cv2.imshow("Kamera",frame)
    if cv2.waitKey(1) & 0xff==ord("q"):
        break

cv2.destroyAllWindows()    