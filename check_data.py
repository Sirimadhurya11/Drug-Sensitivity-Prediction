
import zipfile
import pandas as pd

ZIP_PATH = "data/processed_data.zip"

files = {
    "response": "processed_data/GDSC/drug_response/GDSC.RESP.negLog10IC50.txt",
    "chemical": "processed_data/GDSC/morgan_fingerprint/GDSC.CHEM.MF.txt",
    "drug_pathway": "processed_data/GDSC/pathway_enrichment/DGNet/GDSC.DGNet.NetPEA.txt",
    "expression": "processed_data/GDSC/pathway_enrichment/EXP/GDSC.EXP.ssGSEA.txt",
    "mutation": "processed_data/GDSC/pathway_enrichment/MUT/GDSC.MUT.NetPEA.txt",
    "cnv": "processed_data/GDSC/pathway_enrichment/CNV/GDSC.CNV.NetPEA.txt"
}

data = {}

print("\n========== GDSC DATA CHECK ==========\n")

with zipfile.ZipFile(ZIP_PATH, "r") as archive:
    for name, path in files.items():
        print("Reading:", name)

        with archive.open(path) as file:
            df = pd.read_csv(file, sep="\t", index_col=0)

        df.index = df.index.astype(str).str.strip()
        df.columns = df.columns.astype(str).str.strip()

        data[name] = df

        print("Shape:", df.shape)
        print("First 5 row IDs:", list(df.index[:5]))
        print("First 5 column names:", list(df.columns[:5]))
        print()

response = data["response"]

drug_sets = [
    set(response.index),
    set(data["chemical"].index),
    set(data["drug_pathway"].index)
]

cell_sets = [
    set(response.columns),
    set(data["expression"].index),
    set(data["mutation"].index),
    set(data["cnv"].index)
]

common_drugs = set.intersection(*drug_sets)
common_cells = set.intersection(*cell_sets)

print("========== MATCHING RESULTS ==========")
print("Common drugs:", len(common_drugs))
print("Common cancer cell lines:", len(common_cells))

print("\nSample common drugs:")
print(sorted(common_drugs)[:10])

print("\nSample common cell lines:")
print(sorted(common_cells)[:10])

print("\n========== CHECK COMPLETE ==========")
