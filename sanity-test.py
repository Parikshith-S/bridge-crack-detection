import glob, os

root = r"D:\Bridge_Data\Bridge_Crack_Library"
print(len(glob.glob(os.path.join(root, "Noise images", "Image", "*.jpg"))))
print(len(glob.glob(os.path.join(root, "Noise images", "Label", "*.png"))))
