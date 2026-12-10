import os 
import pandas as pd 


root = r"C:\Users\Rahul Yadav\Downloads\Animal Classification Data\test"
image = []
bbox = []
for sub_fol in os.listdir(root):
    if os.path.isdir(root):
        files = os.path.join(root,sub_fol)
        for img in os.listdir(files):
            img_path = os.path.join(files,img)
            file_name = os.path.basename(img_path)
            name = file_name.split(".")[0]
            if(name == "Label"):
                continue
            name = name + ".txt"            
            bbox_path = os.path.join(root,sub_fol,"label",name)
            image.append(img_path)
            bbox.append(bbox_path)
tp = {"Image":image,"Bbox":bbox}
df = pd.DataFrame(data=tp)
df.to_csv('img_bbox_test.csv',index=False)