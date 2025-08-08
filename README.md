# **PhaseOM**

The implementation of the paper "PhaseOmniMapper : computational deconvolution of LLPS mechanism from proteome-wide Scaffold/Client classification to key residue detection via hybrid architectures".

# **Requirements**
- python           3.8.18 
* tensorflow-gpu   2.7.0
+ torch            2.4.1
- Biopython
* Pandas
+ numpy
- matplotlib
* sklearn
+ openssl          3.0.16

# **ESMFold environment construction and usage instructions**
This project includes using ESMFold to predict the spatial structure of proteins, which relies on the environment configuration file to facilitate the rapid construction of the running environment.

# **Environmental Installation and Usage**
1. Install using Conda
```bash
conda env create -f environment.yml
conda activate esmfold_env
```
2. Install using pip
```bash
pip install -r requirements.txt
```
3. Usage
```bash
python esmfold.py --fasta "data_path"     #Change the address to the fasta file address
```
# **Usage**

We implemented the PhaseOmniMapper model using the Tensorflow 2.7.0 and Torch 2.4.1 deep learning frameworks and trained the model on an Nvidia RTX4090 GPU.

# **Constructing the IDR-LLPS dataset**
Use IDR1.py and IDR2.py to process scaffold protein and customer protein data in turn. We provide PDB files of the example data in each model code.
```bash
python IDR1.py --pdb_folder "pdb_folder_path" --output_root "idr_results_path"     #Change the input address to the address of the pdb folder
python IDR2.py --idr_folder "final_idrs_path" --filtered_folder "filtered_idr_results_path"     #The final_idrs folder is in the idr_results folder that we output from IDR1.py
```
# **Training the model**
We will train three models to predict key residues in scaffold proteins, client proteins or IDR-LLPS, LLPS.

## **Scaffold**
1. To train a PhaseOM model to predict scaffolds, you need to prepare the PDB file in CSV format using PDBProcess.py.
```bash
python PDBProcess.py --positive_folder "scaffold_pdb_path" --negative_folder "non-LLPS_pdb_path" --output_csv "scaffold_non-LLPS.csv" --cmap_thresh 10
#The input address can be replaced with the PDB example folder address of scaffold proteins and non-LLPS proteins
```
2. You can obtain the feature matrix obtained using ProtT5, which can be obtained from https://github.com/agemagician/ProtTrans/blob/master/Embedding/TensorFlow/Advanced/ProtT5-XL-UniRef50.ipynb. Similarly, we also provide the npy file of the sample data in the file. You can use files such as scaffold_non-LLPS.npy to train the model.

3. We provide PDB files, npy files and csv files processed by PDBProcess.py for example scaffold proteins and non-LLPS proteins, which can be directly input for model training and prediction.

## **Client or IDR-LLPS**
1、 Similarly, we also provide sample data for client proteins and non-LLPS in fasta files. client_non-LLPS.csv is the input feature file obtained from the sample data. For IDR-LLPS and nonIDR-LLPS, we also provide example data in the fasta file and its corresponding PDB file. select_features.csv is the input feature file after the example data is selected，can be used directly. 

2、 When predicting client proteins and IDR-LLLPS, RF+RFE.py is used to select the optimal feature space before training.

3、Use train_predict_client.py to train and predict client proteins.
```bash
python train_predict_client.py --input_csv "client_non-LLPS.csv" --output_dir "results_path"      #client_non-LLPS.csv is the optimal feature of the sample data after feature selection. Replace the address to run it directly.
```
4、Use train_predict_idr.py to train and predict IDR-LLPS.
```bash
python train_predict_idr.py --input_csv "select_features.csv"       # select_features.csv is the optimal feature of the sample data after feature selection. Replace the address to run it directly.
```

## **Key residues**
We provide the features of the example IDR-LLPS and combined_features.csv as the model input features. Use train_predict.py to train and predict key residues in IDR-LLPS proteins.
```bash
python train_predict.py --data_path "combined_features.csv" --output_dir "results_path" --epochs 50
```
# **Human α-synuclein prediction**
1. The PDB file of human α-synuclein was obtained using esmfold.py, and the feature matrix was extracted using ProtT5, which was then integrated with the obtained CSV file of physicochemical properties as input. P3784-1.csv, P37840-2.csv and P37840-3.csv are the obtained feature input files.

2. Predicting LLPS propensity of human α-synuclein using predict.py.
```bash
python predict_idr.py --input_csv "P37840-1.csv"     #Take P37840-1 as an example, replace it with the address where the file is located and run it.
```
3. The trained mean_std.npz, final_model.pth, feature_columns.txt and onehot_encoder.pkl are in the α-synuclein folder.

# **Data**
Because the file is too large to upload, the customer protein and the model weight file obtained by IDR-LLPS are not uploaded. If you need this or other data, please contact cangzhijia@dlmu.edu.cn.

# **Notification of commercial use**
Commercialization of this product is prohibited without our permission.




