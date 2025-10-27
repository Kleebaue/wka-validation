# Correction of Geo-locations from Windpowerplants using RetinaNet based Object Regression network

The project implements a RetinaNet based,trained object detector for the validation of an existing dataset of wind turbines. 

## Installation
- first part: fully lend by [keras-retinanet](https://github.com/fizyr/keras-retinanet)

1) Clone the [keras-retinanet](https://github.com/fizyr/keras-retinanet) repository.
2) In the repository, execute `pip install . --user`.
   Note that due to inconsistencies with how `tensorflow` should be installed,
   this package does not define a dependency on `tensorflow` as it will try to install that (which at least on Arch Linux results in an incorrect installation).
   Please make sure `tensorflow` is installed as per your systems requirements.
3) Alternatively, you can run the code directly from the cloned  repository, however you need to run `python setup.py build_ext --inplace` to compile Cython code first.
4) Optionally, install `pycocotools` if you want to train / test on the MS COCO dataset by running `pip install --user git+https://github.com/cocodataset/cocoapi.git#subdirectory=PythonAPI`.

- second part: install additional packages with `pip install -y geopandas, multiprocessing, rasterio, cv2, configparser, psycopg2, cx-oracle` . 

## :warning: Deprecated
This repository is deprecated in favor of the [torchvision](https://github.com/pytorch/vision/) module.
This project should work with keras 2.4 and tensorflow 2.3.0, newer versions might break support.
For more information, check [here](https://github.com/fizyr/keras-retinanet/issues/1471#issuecomment-704187205).

## Testing Installation
An example of testing the network can be seen in [this Notebook](https://github.com/delftrobotics/keras-retinanet/blob/master/examples/ResNet50RetinaNet.ipynb).
In general, inference of the network works as follows:
```python
boxes, scores, labels = model.predict_on_batch(inputs)
```

Where `boxes` are shaped `(None, None, 4)` (for `(x1, y1, x2, y2)`), scores is shaped `(None, None)` (classification score) and labels is shaped `(None, None)` (label corresponding to the score). In all three outputs, the first dimension represents the shape and the second dimension indexes the list of detections.

Loading models can be done in the following manner:
```python
from keras_retinanet.models import load_model
model = load_model('/path/to/model.h5', backbone_name='resnet50')
```

## Preprocessing 
contains functions to generate training samples using 
utm 32n coordinates and DOP20 images. Furthermore data sets can be 
prepared according to the CSV Annotation format for training an 
object detector. Further information can be found [here](/preprocessing)

## Training
`keras-retinanet` can be trained using [this](https://github.com/fizyr/keras-retinanet/blob/master/keras_retinanet/bin/train.py) script.
Note that the train script uses relative imports since it is inside the `keras_retinanet` package.
If you want to adjust the script for your own use outside of this repository,
you will need to switch it to use absolute imports.

If you installed `keras-retinanet` correctly, the train script will be installed as `retinanet-train`.
However, if you make local modifications to the `keras-retinanet` repository, you should run the script directly from the repository.
That will ensure that your local changes will be used by the train script.

The default backbone is `resnet50`. You can change this using the `--backbone=xxx` argument in the running script.
`xxx` can be one of the backbones in resnet models (`resnet50`, `resnet101`, `resnet152`), mobilenet models (`mobilenet128_1.0`, `mobilenet128_0.75`, `mobilenet160_1.0`, etc), densenet models or vgg models. The different options are defined by each model in their corresponding python scripts (`resnet.py`, `mobilenet.py`, etc).

Trained models can't be used directly for inference. To convert a trained model to an inference model, check [here](https://github.com/fizyr/keras-retinanet#converting-a-training-model-to-inference-model).

further information and calls to train the wka recognition network are summarized under [training](/training/README.md). 

### Annotations format
The CSV file with annotations should contain one annotation per line.
Images with multiple bounding boxes should use one row per bounding box.
Note that indexing for pixel values starts at 0.
The expected format of each line is:
```
path/to/image.jpg,x1,y1,x2,y2,class_name
```
By default the CSV generator will look for images relative to the directory of the annotations file.

Some images may not contain any labeled objects.
To add these images to the dataset as negative examples,
add an annotation where `x1`, `y1`, `x2`, `y2` and `class_name` are all empty:
```
path/to/image.jpg,,,,,
```

### Class mapping format
The class name to ID mapping file should contain one mapping per line.
Each line should use the following format:
```
class_name,id
```

Indexing for classes starts at 0.
Do not include a background class as it is implicit.

## Training
For training on a [custom dataset], a CSV file can be used as a way to pass the data.
See below for more details on the format of these CSV files.
To train using your CSV, run:
```shell
# Running directly from the repository:
keras_retinanet/bin/train.py csv /path/to/csv/file/containing/annotations /path/to/csv/file/containing/classes

# Using the installed script:
retinanet-train csv /path/to/csv/file/containing/annotations /path/to/csv/file/containing/classes
```

## Training / Evaluation
includes examples that allows to display statistics for the analysis of trained models  
For further information see [here](training/README.md)

## Workscripts
Includes several scripts that were used for the elaboration of previous tasks
 
## Data explanation for Application of Core energy market data register Geo-Location Site Correction:

### Digital Orthophotos
The Digital Orthophotos (DOP) of Germany represent georeferenced and differentially rectified aerial imagery from the surveying administrations of Germany's federal states. 
These images accurately depict the Earth's surface within the borders of the Federal Republic of Germany, with a ground resolution of 20 cm being utilized in this study. 
The dataset comprises both color images (RGB) and infrared images, including color infrared (CIR) images. For this research, the RGB color composite images, which incorporate the red, green, and blue channels, 
have been chosen. They come with a positional accuracy of ±0.4 m standard deviation. Images of the whole of Germany are available, each as tiles with a coverage of 1 x 1 km, i.e. 5000 x 5000 px each. 
A file with meta information is attached to each tile, which contains the time the image was taken. 

### Core energy market data register
The Core Energy Market Data Register (German: Marktstammdatenregister, MaStR) is a register maintained by the Federal Network Agency for the German electricity and gas market. 
The register, which went live in 2019, contains daily updated information on players and facilities in the grid-bound energy supply market. 
It is intended that market players such as system operators, grid operators and energy suppliers register their systems. In addition to registered electricity generation units, 
large-scale consumers are also listed in the register. On the producer side, location information, performance values or specific plant characteristics are provided for wind turbines, 
solar photovoltaic systems, biomass plants, hydropower plants and conventional plants. The register provides a wide range of information for wind turbines. For example, the registration date, 
commissioning date, rated power, remote controllability and current operating status, as well as the manufacturer, type designation, hub height and rotor diameter can be retrieved. 
Address data is publicly available at zip code level, detailed address information such as coordinates is provided for the majority of the turbines, so that of more than 
32,788 turbines listed in operation (November 21, 2023), 31,892 contain coordinates. (Internal note: The data record can be loaded on the oracle db applik-20 master database on a daily basis)

### Data preprocessing
The preparation of training data comprises multiple steps. Initially, all wind turbines registered in the MaStR are loaded. A pre-filtering process is then applied, focusing exclusively on wind turbines with operational status labeled as "in operation". Additionally, the turbines must be categorized as "onshore", and only systems with available geo-coordinates are considered. Finally, turbines situated outside the German federal border are excluded under the assumption that their location data is inaccurate. Existing coordinates of the turbines are provided with a static buffer of 30 meter radius in order to obtain an area-like imprint of the point coordinates. These are required for the subsequent regressive localization method. To generate training and application image data, the wind turbine location data is integrated with DOPs. To align with the requirements of RetinaNet, DOP tiles, each measuring 5,000 x 5,000 pixels, are further divided into 1,000 x 1,000 pixel tiles. A methodical differentiation is applied to training and application images. For training, the cut edges are statically selected to generate 15 tiles from each original tile, as illustrated on the left side in following Figure.
This approach ensures that wind turbines are not consistently positioned at the center of the image sections. Conversely, for application images, the wind turbine location is designated as the centroid of the image, as depicted on the right side in Figure~\ref{fig_wka_split}. Approximately 12,000 images are produced, each containing at least one wind turbine. 

<p align="center">
  <img src="figures/wka_split.png">
  <figcaption>The two methods of processing the DOPs are shown in comparison. The left-hand side shows an example of static cutting of the training images, while the right-hand side shows cutting using the coordinates of the WPPs as a centroid. The black lines represent the cutting edges, the blue dots the coordinates of the WPPs. </figcaption>
</p>

This dataset is utilized for the initial training. To ensure the utilization of highly suitable image data in the subsequent, second training, samples generated automatically undergo manual inspection. This process identifies and removes instances with incorrect coordinates stored in MaStR, imprecise coordinates, and image scenes with insufficient resolution. The reselection results in the elimination of an additional 5,000 unsuitable images, yielding a dataset of 7,000 images for the second training. The primary emphasis is on the precise localization of wind turbines, ensuring that the center of the regression boxes accurately represents the tower's exact ground location. As illustrated in following Figure, several samples are depicted to exemplify their suitability.

<p align="center">
  <img src="figures/sample_choice.png">
  <figcaption>Samples based on their suitability for training. The images marked in red are unsuitable due to incorrect position or poor image resolution, the images marked in yellow contain wind turbines that are clearly visible but were rejected for fine-tuning due to their inaccurate position. The images marked in green contain turbines whose tower base is located directly in the center of the respective boxes. </figcaption>
</p>

## Application Geo-Location Site Correction
used script can be found [here](/workscripts/predict_wkas_from_dop_run_20231121.py)
This section presents the  results of the analysis of onshore wind turbines. 
The dataset included a total of 30,326 operational onshore wind turbines. Geographical selection revealed that 55 of the wind turbine coordinates were located 
outside the country's borders. In addition, 1,397 turbines were identified whose aerial images are considered too old as they were taken before the wind turbines were commissioned. 
The validation methodology was also used to identify 1,699 incorrect location data. Here, there must be a deviation of at least 100 meters from the coordinates in the MaStR. 
There remain 27,130 wind turbine location data could be identified as correct (within 100 m accuracy). 
These are considered in the following sensitive with regard to their deviation.

<p align="center">
  <img src="figures/positives.png">
  <figcaption>True positive examples from the application are presented as follows. The upper row displays instances featuring clearly visible and accurately identified wind turbines, where the centroid of the regression boxes serves as the base of the tower. The bottom row, shows correctly detected wind turbines, with less clear representation in the images. </figcaption>
</p>


<p align="center">
  <img src="figures/negatives.png">
  <figcaption>False positive and false negative examples from the application are summarized in the following. The top line represents incorrectly identified wind turbine, false positives. The bottom line shows turbines that have not been detected. </figcaption>
</p>



