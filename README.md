
# Methylation Cancer Detection (Hackathon Project)

This project implements a high-performance machine learning pipeline to detect cancer from DNA Methylation data (TCGA Dataset).

## Results
* **Accuracy:** 100% (Holdout), 98.7% (CV Mean)
* **Key Biomarkers:** cg10249542, cg23254163 (GSTM1 Promoter regions)

## How to Run
1. **Setup:**
   `pip install -r requirements.txt`

2. **Data:**
   Download the TCGA methylation `.tsv` file and place it in the root folder.

3. **Preprocessing:**
   Run `python 01_preprocess.py` to convert the 6.7GB text file into a compressed binary format (`data_fast.pkl`).

4. **Analysis:**
   Run `python 02_train_validate.py` to train Random Forest, Logistic Regression, and GBT models and generate plots.
