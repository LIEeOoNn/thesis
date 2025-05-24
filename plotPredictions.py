from helpers import * 

input_imgs = imreaddir("/home/student-peplau/thesis/GeoWizard/geowizard/input/capturestage/frame_00001/rgb")
print("read")  
pred_3_10 = imreaddir("/home/student-peplau/thesis/GeoWizard/geowizard/output/frame_00001_3_10/normal_colored")
print("read")  
pred_10_50 = imreaddir("/home/student-peplau/thesis/GeoWizard/geowizard/output/frame_00001_10_50/normal_colored")
print("read")  
masked_3_10 = imreaddir("/home/student-peplau/thesis/GeoWizard/geowizard/output/frame_00001_3_10_masked/normal_colored")
print("read")  
masked_10_50 = imreaddir("/home/student-peplau/thesis/GeoWizard/geowizard/output/frame_00001_10_50_masked/normal_colored")
print("read")  

labels = ["Input", "3_10", "10_50", "mask_3_10", "mask_10_50"]

rows = [input_imgs, pred_3_10, pred_10_50, masked_3_10, masked_10_50]
print("trying plot")
plot_pred(rows,labels)
