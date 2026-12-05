
import zipfile
import numpy as np
import pandas as pd
from pathlib import Path

ZIP_PATH = "data/processed_data.zip"
OUTPUT_PATH = "data/training_data.npz"

files = {
    "response": "processed_data/GDSC/drug_response/GDSC.RESP.negLog10IC50.txt",
    "chemical": "processed_data/GDSC/morgan_fingerprint/GDSC.CHEM.MF.txt",
    "drug_pathway": "processed_data/GDSC/pathway_enrichment/DGNet/GDSC.DGNet.NetPEA.txt",
    "expression": "processed_data/GDSC/pathway_enrichment/EXP/GDSC.EXP.ssGSEA.txt",
    "mutation": "processed_data/GDSC/pathway_enrichment/MUT/GDSC.MUT.NetPEA.txt",
    "cnv": "processed_data/GDSC/pathway_enrichment/CNV/GDSC.CNV.NetPEA.txt"
}


def read_table(archive, path):
    with archive.open(path) as file:
        df = pd.read_csv(file, sep="\t", index_col=0)

    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()

    return df


print("\n========== BUILDING PATHDSP DATASET ==========\n")

# Load all six data files
with zipfile.ZipFile(ZIP_PATH, "r") as archive:
    data = {
        name: read_table(archive, path)
        for name, path in files.items()
    }

# Drug response matrix
response = data["response"].apply(
    pd.to_numeric, errors="coerce"
)

# Find common drugs
common_drugs = (
    response.index
    .intersection(data["chemical"].index)
    .intersection(data["drug_pathway"].index)
)

# Find common cancer cell lines
common_cells = (
    response.columns
    .intersection(data["expression"].index)
    .intersection(data["mutation"].index)
    .intersection(data["cnv"].index)
)

print("Common drugs:", len(common_drugs))
print("Common cancer cell lines:", len(common_cells))

# Prepare drug features
drug_features = pd.concat(
    [
        data["chemical"].add_prefix("CHEM_"),
        data["drug_pathway"].add_prefix("DGNET_")
    ],
    axis=1
).loc[common_drugs]

# Prepare cancer cell features
cell_features = pd.concat(
    [
        data["expression"].add_prefix("EXP_"),
        data["mutation"].add_prefix("MUT_"),
        data["cnv"].add_prefix("CNV_")
    ],
    axis=1
).loc[common_cells]

# Convert feature values to numeric
drug_features = drug_features.apply(
    pd.to_numeric, errors="coerce"
).fillna(0)

cell_features = cell_features.apply(
    pd.to_numeric, errors="coerce"
).fillna(0)

# Align response matrix
response = response.loc[common_drugs, common_cells]

response_values = response.to_numpy(dtype=np.float32)

# Keep only available response values
drug_indices, cell_indices = np.where(
    np.isfinite(response_values)
)

# Create feature matrices
drug_matrix = drug_features.to_numpy(dtype=np.float32)
cell_matrix = cell_features.to_numpy(dtype=np.float32)

# Combine drug and cell features for training
X = np.concatenate(
    [
        drug_matrix[drug_indices],
        cell_matrix[cell_indices]
    ],
    axis=1
)

y = response_values[drug_indices, cell_indices]

# Feature names
feature_names = (
    list(drug_features.columns) +
    list(cell_features.columns)
)

# Save drug and cell IDs
drug_ids = np.asarray(common_drugs, dtype=str)
cell_ids = np.asarray(common_cells, dtype=str)

# Create data directory
Path("data").mkdir(exist_ok=True)

# Save all information needed by the model and website
np.savez_compressed(
    OUTPUT_PATH,
    X=X,
    y=y,
    feature_names=np.asarray(feature_names, dtype=str),
    drug_ids=drug_ids,
    cell_ids=cell_ids,
    drug_feature_matrix=drug_matrix,
    cell_feature_matrix=cell_matrix,
    pair_drug_indices=drug_indices,
    pair_cell_indices=cell_indices
)

print("\n========== DATASET CREATED ==========")
print("Training examples:", len(y))
print("Total input features:", X.shape[1])
print("Drug feature matrix:", drug_matrix.shape)
print("Cell feature matrix:", cell_matrix.shape)
print("Response matrix:", response_values.shape)
print("Saved to:", OUTPUT_PATH)
print("\nDataset preparation complete!")
