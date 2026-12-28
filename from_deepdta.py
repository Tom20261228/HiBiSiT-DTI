"""Recover binary outcomes and, optionally, curated molecular inputs from verified local DeepDTA files."""
from common import ROOT, DS, read
from pathlib import Path
import argparse, csv, hashlib, json, math, pickletools, struct

def digest(value):
    return hashlib.sha256(value).hexdigest()

def convert(dataset, folder, output=None):
    data = ROOT / "data"
    info = json.loads((data/"input_files.json").read_text("utf8"))[dataset]
    def load(name):
        b = (folder/name).read_bytes()
        if digest(b) != info["files"][name]:
            raise ValueError(f"Input checksum mismatch for {dataset}/{name}. Use the original bytes.")
        return b
    # Extract the numeric payload without executing pickle instructions.
    buf, = [a.encode("latin1") for op,a,_ in pickletools.genops(load("Y"))
            if op.name == "BINSTRING" and len(a)>5000]
    n = info["n_targets"]
    y = struct.unpack("<%dd" % (info["n_ligands"]*n), buf)
    pairs = read(data/dataset/"pairs.csv.gz")
    mapping = read(data/dataset/"source_rows.csv.gz")
    labels, records = {}, []
    if output:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize as std
        RDLogger.DisableLog("rdApp.warning")
        ligands, proteins = [list(json.loads(load(k)).values()) for k in ("ligands_iso.txt","proteins.txt")]
        dh, th = [{x["index"]:x["input_sha256"] for x in read(data/dataset/(k+".csv.gz"))}
                  for k in ("drugs","targets")]
        cache = {}
    for link, pair in zip(mapping,pairs,strict=True):
        r = link["row"]
        assert pair["row"] == r and r not in labels
        i, j = int(link["ligand_index"]), int(link["protein_index"])
        assert 0 <= i < info["n_ligands"] and 0 <= j < n
        v = y[i*n+j]
        assert math.isfinite(v)
        if dataset == "Davis":
            assert v <= 1000 or v >= 10000
            labels[r] = int(v <= 1000)
        else:
            labels[r] = int(v >= 12.1)
        if output:
            if i not in cache:
                mol = Chem.MolFromSmiles(ligands[i])
                parent = std.FragmentParent(std.Cleanup(mol))
                clean = std.Uncharger().uncharge(parent)
                variants = [Chem.MolToSmiles(x,canonical=True,isomericSmiles=True) for x in (clean,parent,mol)]
                cache[i] = next((s for s in variants+[ligands[i]] if digest(s.encode())==dh[pair["drug"]]),None)
            s, seq = cache[i], proteins[j].strip().upper()
            if not s or digest(s.encode()) != dh[pair["drug"]] or digest(seq.encode()) != th[pair["target"]]:
                raise ValueError(f"Entity mismatch at {dataset} row {r}, ligand {i}, protein {j}")
            records.append((s,seq,labels[r]))
    if output:
        with output.open("x",newline="",encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(("SMILES","Protein","Y"))
            w.writerows(records)
    return labels

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=DS.values())
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    print(args.dataset,len(convert(args.dataset,args.folder,args.output)),"matched records")
