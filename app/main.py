import cv2

fileInput = "./image.jpg"
fileOutput = "./output.jpg"
GREEN = (99, 255, 55)

faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

image = cv2.imread(fileInput)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
faceRects = faceCascade.detectMultiScale(
    gray,
    scaleFactor=1.05,
    minNeighbors=21,
    minSize=(200,200)
)
for rect in faceRects:
    cv2.rectangle(image, rect, GREEN, 20)

cv2.imwrite(fileOutput, image)
