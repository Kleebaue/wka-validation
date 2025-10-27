## system call to check the completeness and correctness of the training and test samples, this must be executed in the conda environment keras-retinanet
nice retinanet-debug csv /wka_validation/train/german_wka_annotable_train.csv /wka_validation/train/germany_wka_classes.csv

nice retinanet-debug csv /wka_validation/train/german_wka_annotable_test.csv /wka_validation/train/germany_wka_classes.csv

## training
nice retinanet-train --steps 20 --epochs 100 --backbone resnet101 --snapshot-path /share/data1/mkleebauer/retinanet/wka/snapshot --tensorboard-dir /share/data1/mkleebauer/retinanet/wka/tensorboard csv /share/data1/mkleebauer/wind/german_wka_annotable_train.csv /share/data1/mkleebauer/wind/germany_wka_classes.csv
--val-annotations /share/data1/mkleebauer/wind/german_wka_annotable_test.csv


## convert to use for detection
nice retinanet-convert-model /share/data1/mkleebauer/retinanet/wka/snapshot/resnet101_csv_20.h5 
/share/data1/mkleebauer/retinanet/wka/interference/resnet101_csv_20.h5

## evaluate 
nice retinanet-evaluate csv /share/data1/mkleebauer/wind/german_wka_annotable_test.csv 
/share/data1/mkleebauer/retinanet/wka/snapshot/resnet101_csv_06.h5
