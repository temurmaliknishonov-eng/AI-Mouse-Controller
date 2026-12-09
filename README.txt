AI Mouse Controller

I'm building a virtual mouse in Python that lets you control your computer using hand gestures and a regular webcam.

I decided not to use MediaPipe or any pretrained hand tracking models because I wanted to understand how hand tracking actually works under the hood. Instead, I'm building my own tracker with OpenCV and NumPy. Eventually, I want to train my own neural network for gesture recognition.

How it works so far

The program captures frames from the webcam and converts them from BGR to HSV. From there, it creates a skin color mask and removes small bits of noise using erosion and dilation.

Once the mask is ready, the program finds contours and uses convex hull analysis to figure out which objects might be hands. It then estimates the position of the hand and draws its outline on the camera feed.

One problem I ran into pretty early was that the tracker kept detecting my face instead of my hand. Apparently, wearing glasses doesn't help either. The contour around my face had enough irregularities to pass the hand detection check.

For now, I've added a region of interest (ROI) to limit where the program looks for hands. It's not a perfect solution, but it makes testing easier.

Getting started

You'll need Python, OpenCV and NumPy.

Install the dependencies:

python -m pip install opencv-python numpy

Run the tracker:

python handtrack.py

Put your hand inside the tracking area. You'll see two windows: the webcam feed with detected contours and the binary mask used for detection.

Press Esc to exit.

Things I still need to fix

Lighting is probably the biggest issue right now. Changing the lighting can mess up the skin color mask, and objects with similar colors sometimes get detected as hands.

The tracker also struggles with closed hands because the current detection method relies heavily on the shape of an open palm.

Actual mouse control isn't implemented yet. I'm focusing on getting the hand tracking working properly first.