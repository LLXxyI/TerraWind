# TerraWind: A deep learning-based near-surface winds downscaling model for complex terrain region



## Environment Installation

```bash
pip install -r requirements.txt
```

# Description of the Various Python Modules and Scripts

- `model_save/` 
  Folder for saving models of each TerraWind module.

- `modules/` 
  Folder containing the script files for each TerraWind module.
  - `AdaptNet.py` 
    Implementation code for the AdaptNet module.
  
  - `GraphNet.py` 
    Implementation code for the GraphNet module.
  
  - `WTA.py` 
    Implementation code for the WTA module.
  
  - `functions.py` 
    Code to calculate slope, aspect, and time features.
  
  - `progsettings.py` 
    Configuration module to set whether GPUs or CPU should be used for the deep learning part of TerraWind.
  
  - `downscale_main.py` 
    Main downscaling function that calls each module to execute downscaling examples.
  
- `requirements.txt` 
  List of libraries required to run TerraWind, which can be installed using pip or conda.

- `README.md` 
  Description document of TerraWind.

## Inference

```shell
python downscale_main.py
```

The `downscale_main.py` module mainly contains `the downscale() function`. This function first initializes the model and loads the model parameters saved after training. All models are set to evaluation mode,  which allows the batch normalization layers to normalize using the mean and variance saved during training, and the Dropout layers are turned off.

Next, the function inputs data into each module. The WTA module mainly utilizes 2D terrain data and wind field data to generate predictions of the spatial correlation between wind and terrain through Convolutional Neural Network (CNN). The GraphNet module, on the other hand, utilizes Graph Neural Networks (GNN) to aggregate information from discrete station information to generate predictions.

These two modules operate independently, and finally AdaptNet adaptively integrates the predictions from both modules based on geographic location information and station density information to generate the final prediction. This example demonstrates model loading and inference using random input data. It can be easily adapted to use different data for retraining.



## Acknowledgement

The implementation is based on [Dujardin/Wind-Topo](https://gitlabext.wsl.ch/dujardin/wind-topo). Thanks for their open source code.
