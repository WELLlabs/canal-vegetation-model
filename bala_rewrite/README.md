# Experimental
> This is an experimental rewrite for productization.

I ran the test_canal_AI.ipynb file in Google Colab T4 GPU runtime.
1. connect the Google Drive to the Google Colab runtime
2. upload the following file to the root `/content` directory
    - requirements.txt
    - training.py
    - testing.py
    - production.py
    - utils.py

## Script Execution

```
pip install -r requirements.txt
```

### Training

Supply the path of the training data as argument,
```
python training.py /path/to/train_data
```
use `--worker` argument for multithreading the Drone image read from Google Drive.
```
python training.py /path/to/train_data --workers 8
```

The Training script will generate the following files in the `./model` directory,
1. vegetation_blockage_model.pkl
2. structural_damage_model.pkl
3. training_samples.csv
4. training_metadata.json

To change the output directory use the `--model-dir` argument.
```
python training.py /path/to/train_data --workers 8 --model-dir /path/to/model
```

#### Training Files
- 'TLBC_D95_ATTANUR_1_ortho.tif'
- 'TLBC_D95_SHAKAPUR_ortho.tif'
- 'TLBC_D95_ATTANUR_2_ortho.tif'
- 'TLBC_D95_ATTANUR_3_ortho.tif'
- 'TLBC_D95_ATTANUR_4_ortho.tif'
- tlbc_blockage_reaches.shp
- tlbc_segments.shp

### Testing
Supply the path of the training data as argument, `.pkl` files are available at `./model` directory
```
python testing.py /path/to/test_data
```
If the model files are in a different directory
```
python testing.py /path/to/test_data --model-dir /path/to/model
```
use `--worker` argument for multithreading the Drone image read from Google Drive.
```
python testing.py /path/to/test_data --workers 8
```
If the training and testing data has an overlap use
```
python testing.py /content/test_data --exclude-train-overlap
```

The Training script will generate the following files in the `./metrics` directory,
1. predictions.csv
2. classification_report.txt
3. metrics.json
4. confusion_matrix_damage.png
5. confusion_matrix_blockage.png

#### Testing Files
- 'NRBC_D10_MISSION_1_ortho.tif'
- 'NRBC_D10_Survey_1_ortho.tif'
- nrbc_segments.shp

### Production
Supply the path of the input drone image file as argument
```
python production.py /path/to/image.tif
```
use `--worker` argument for multithreading the Drone image read from Google Drive.
```
python production.py /path/to/image.tif --workers 8
```
Can supply canal alignment shapfile with centreline for detecting the canal using `--alignment` argument.
```
python production.py /path/to/image.tif --alignment /path/to/centreline.shp
```

The script will generate the GeoJSON file in the `./output` directory.
