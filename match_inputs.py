"""Join user-supplied, curated records to fixed assignments by input digest."""
import argparse, csv, gzip, hashlib
from pathlib import Path
from common import ROOT, read, DS, RS

def digest(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()

def save(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    first = next(records)
    with gzip.open(path, "xt", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DS.values())
    parser.add_argument("input", type=Path, help="CSV or CSV.gz with SMILES,Protein,Y")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    src = ROOT / "data" / args.dataset
    dest = args.destination / args.dataset
    pairs = read(src / "pairs.csv.gz")
    ids = {(r["drug"],r["target"]):r["row"] for r in pairs}
    entities = [{r["input_sha256"]:r["index"] for r in read(src / (k+".csv.gz"))}
                for k in ("drugs","targets")]
    labels, drugs, proteins = {}, {}, {}
    skipped = 0
    for record in read(args.input):
        smi, seq = record["SMILES"], record["Protein"]
        d, t = entities[0].get(digest(smi)), entities[1].get(digest(seq))
        pair = ids.get((d,t))
        if pair is None:
            skipped += 1
            continue
        y = record["Y"]
        if y not in ("0","1") or labels.setdefault(pair,y) != y:
            raise ValueError("Invalid or conflicting label at row "+pair)
        drugs[d], proteins[t] = smi, seq
    if len(labels) != len(pairs):
        raise ValueError(f"Matched {len(labels)} of {len(pairs)} pairs. Check curation and exact encoding.")
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"drugs.csv.gz", (dict(drug_id=k, SMILES=v) for k,v in drugs.items()))
    save(dest/"targets.csv.gz", (dict(protein_id=k, Protein=v) for k,v in proteins.items()))
    save(dest/"pairs.csv.gz", (dict(pair_id=p["row"], drug_id=p["drug"],
         protein_id=p["target"], Y=labels[p["row"]]) for p in pairs))
    for regime in RS:
        for f in "12345":
            folder = dest/regime/f
            split = read(src/regime/f"fold{f}_split.csv.gz")
            scores = read(src/regime/f"fold{f}_scores.csv.gz")
            save(folder/"partition.csv.gz", (dict(partition=r["partition"],pair_id=r["row"]) for r in split))
            save(folder/"scores.csv.gz", (dict(pair_id=r.pop("row"),**r) for r in scores))
    print(args.dataset, len(labels), "pairs matched,", skipped, "unmatched input rows ignored.")

if __name__ == "__main__":
    main()
