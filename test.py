from helpers import *       
# list of H x W x 3 numpy arrays
input_imgs = imreaddir("GeoWizard/geowizard/input/example")
output_imgs_normal_col = imreaddir("GeoWizard/geowizard/output/normal_colored")
output_imgs_normal_npy = imreaddir("GeoWizard/geowizard/output/normal_npy")
#pred_3_10 = 
#masked_3_10 = 
#pred_10_50 = 
#masked_10_50 = 

rows=[input_imgs, output_imgs_normal_col, output_imgs_normal_npy]
#all_rows = [input_imgs, pred_3_10, masked_3_10, pred_10_50, masked_10_50]

labels =["Input", "colored", "npy"]
#labels = ['Input', 'Pred 3/10', 'Masked 3/10', 'Pred 10/50', 'Masked 10/50']

plot_pred(rows, labels)
