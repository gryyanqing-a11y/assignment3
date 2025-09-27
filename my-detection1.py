import jetson.inference
import jetson.utils
import os

# Initialize the detection network
net = jetson.inference.detectNet("ssd-mobilenet-v2", threshold=0.5)

# Specify your image path
image_path ="/home/nvidia/jetson-inference/examples/humans_0.jpg" 

img = jetson.utils.loadImage(image_path)

if img is None:
    print("Failed to load image at: {image_path}")
    exit(1)

# Run detection
detections = net.Detect(img)
# Display the image
display = jetson.utils.videoOutput("display://0")
display.Render(img)
display.SetStatus("Object Detection on Image")
jetson.utils.cudaDeviceSynchronize()

# Print detection results
print(detections)
jetson.utils.saveImage("/home/nvidia/jetson-inference/examples/human_output1.jpg",img)
