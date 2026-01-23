import cv2
import numpy as np

img1 = cv2.imread('./photo/background.jpg')
img2 = cv2.imread('./photo/ginka.jpg')

img2=cv2.resize(img2,None,fx=0.4,fy=0.4)
kernel = np.ones((5, 5), np.uint8) 
erode_img2=cv2.erode(img2,kernel,iterations=1)
dilated_image = cv2.dilate(img2, kernel, iterations=1)
cv2.imshow('erode_img2', dilated_image)
cv2.imshow('dilated_image', dilated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()