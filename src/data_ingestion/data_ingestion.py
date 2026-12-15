import pandas as pd 
from torch.utils.data import Dataset
from PIL import Image

print("AnimalDS" in dir())   
# class DataIngestion:
#     def get_image(root:str):
#         image = []
#         bbox = []
#         for sub_fol in os.listdir(root):
#             if os.path.isdir(root):
#                 files = os.path.join(root,sub_fol)
#                 for img in os.listdir(files):
#                     img_path = os.path.join(files,img)
#                     file_name = os.path.basename(img_path)
#                     name = file_name.split(".")[0]
#                     name = name + ".txt"
#                     bbox_path = os.path.join(root,"label",name)
#                     image.append(img_path)
#                     bbox.append(bbox_path)
#         return {"Image":image,
#                 "Bbox":bbox}
                
class AnimalDS(Dataset):
    def __init__(self,df,tf):
        self.paths = df['Path'].reset_index(drop = True)
        self.ys = df['label'].reset_index(drop = True) 
        self.tf =tf
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths.iloc[i]).convert('RGB')
        label = self.ys.iloc[i]
        if self.tf:
            img = self.tf(img)
        return img, label








    


