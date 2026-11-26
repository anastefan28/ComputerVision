# VA – Computer Vision Labs

| Folder | Lab |
|---|---|
| `HW1` | Image enhancement (filters) |
| `HW2` | Skin detection (RGB, HSV, YCbCr, Kolkur) |
| `HW3` | Keypoints and location classification |
| `HW4` | Medical image segmentation with U-Net |

## Requirements
Python 3.14 with `opencv-python numpy matplotlib pandas torch`.

## Datasets
The datasets are not included. Put them in these folders before running the notebooks:

| Notebook | Folder | Source |
|---|---|---|
| HW1, HW3 | `lena.tif` | standard test image |
| HW2, HW4 | `HW2/Pratheepan_Dataset`, `HW2/Ground_Truth` | [course page](https://profs.info.uaic.ro/~ancai/VA/lab/skin/) |
| HW2 | `HW2/PartA_Test_Images` | any color images |
| HW3 | `HW3/IIT_DB_selectie/{train,test}/<location>/` | provided by the course |
| HW4 | `HW4/Brain_Tumor/{images,masks}` | [Brain Tumor dataset](https://drive.google.com/file/d/1RyOkJ7yb45P0NCvVqrE3mtmtVgVqwRji/view) |
