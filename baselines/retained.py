"""Study adapters with a portable one-fold entry point. Original network files are loaded separately."""
from common6 import *
import torch, functools, math
from sklearn.metrics import average_precision_score
SOURCES=U

def move_value(value, device):
    """Move tensors and graph containers while leaving metadata unchanged."""
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=device.type == "cuda")
    if isinstance(value, dict):
        return {key: move_value(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_value(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_value(item, device) for item in value)
    if hasattr(value, "to") and value.__class__.__module__.split(".")[0] in {"dgl", "torch_geometric"}:
        return value.to(device)
    return value

def ordered_batches(rows, batch_size, seed, max_batches=None):
    order = np.random.default_rng(seed).permutation(len(rows))
    batches = 0
    for start in range(0, len(order), batch_size):
        if max_batches is not None and batches >= max_batches:
            break
        yield [rows[int(index)] for index in order[start:start + batch_size]]
        batches += 1

def sequential_batches(rows, batch_size, limit=None):
    rows = rows if limit is None else rows[:limit]
    for start in range(0, len(rows), batch_size):
        yield rows[start:start + batch_size]

class Adapter:
    def __init__(self, dataset, settings, output, device):
        self.dataset = dataset
        self.settings = settings
        self.output = output
        self.device = device
        self.batch_size = int(settings["batch_size"])
        self.model = None
        self.optimizer = None
        self.scheduler = None

    def checkpoint(self):
        value = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()}
        if self.scheduler is not None:
            value["scheduler"] = self.scheduler.state_dict()
        return value

    def restore(self, value):
        self.model.load_state_dict(value["model"])
        self.optimizer.load_state_dict(value["optimizer"])
        if self.scheduler is not None and value.get("scheduler") is not None:
            self.scheduler.load_state_dict(value["scheduler"])

    def restore_model(self, value):
        self.model.load_state_dict(value["model"])

    def after_validation(self, score, epoch):
        if self.scheduler is not None:
            self.scheduler.step(score)

def training_parts(rows, size):
    """Keep order and every example, repartition only a final singleton."""
    if len(rows) < 2 or size < 2:
        raise ValueError("BatchNorm training requires at least two samples")
    start = 0
    while start < len(rows):
        remaining = len(rows) - start
        take = min(remaining, size)
        if remaining == size + 1:
            take = 3 if size == 2 else size - 1
        yield rows[start:start + take]
        start += take

class DrugBANAdapter(Adapter):
    def __init__(self, dataset, settings, output, device):
        super().__init__(dataset, settings, output, device)
        source = SOURCES / "DrugBAN"
        os.chdir(source); sys.path.insert(0, str(source))
        os.environ.setdefault("DGLBACKEND", "pytorch")
        import dgl
        from configs import get_cfg_defaults
        from models import DrugBAN, binary_cross_entropy
        self.dgl = dgl; self.loss_function = binary_cross_entropy
        config = get_cfg_defaults(); config.DA.USE = False; config.DA.TASK = False
        self.model = DrugBAN(**config).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=settings["learning_rate"])
        self.root = SHARED / "DrugBAN"

    @functools.lru_cache(maxsize=8192)
    def drug(self, identifier):
        graphs, _ = self.dgl.load_graphs(str(self.root / "drugs" / f"{identifier}.bin"))
        return graphs[0]

    @functools.lru_cache(maxsize=1024)
    def protein(self, identifier):
        return np.load(self.root / "proteins" / f"{identifier}.npy", allow_pickle=False)

    def tensors(self, rows):
        graph = self.dgl.batch([self.drug(row["drug_id"]) for row in rows])
        protein = torch.as_tensor(np.stack([self.protein(row["protein_id"]) for row in rows]), dtype=torch.long)
        labels = torch.as_tensor([int(row.get("Y",0)) for row in rows], dtype=torch.float32)
        return move_value(graph, self.device), protein.to(self.device), labels.to(self.device)

    def logits(self, rows):
        graph, protein, labels = self.tensors(rows)
        *_, logits = self.model(graph, protein)
        return logits, labels

    def train_epoch(self, rows, epoch, max_batches=None):
        self.model.train(); losses = []
        for batch in drugban_batches(rows, self.batch_size, epoch, max_batches):
            self.optimizer.zero_grad(set_to_none=True)
            logits, labels = self.logits(batch)
            _, loss = self.loss_function(logits, labels)
            loss.backward(); self.optimizer.step(); losses.append(float(loss.detach()))
        return float(np.mean(losses)), len(losses)

    @torch.no_grad()
    def predict(self, rows, limit=None):
        self.model.eval(); scores = []
        for batch in sequential_batches(rows, self.batch_size, limit):
            logits, _ = self.logits(batch); scores.extend(logits.sigmoid().reshape(-1).tolist())
        return scores

class ThreeDICEAdapter(Adapter):
    def __init__(self, dataset, settings, output, device):
        super().__init__(dataset, settings, output, device)
        source = SOURCES / "3DICE"
        sys.path.insert(0, str(source))
        from config.cfg import get_cfg_defaults
        from model import Model
        from dataset import collate_fn
        self.collate = collate_fn
        self.model = Model(get_cfg_defaults()).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=settings["learning_rate"],
                                          weight_decay=settings["weight_decay"])
        self.root = SHARED / "3DICE"

    @functools.lru_cache(maxsize=8192)
    def drug(self, identifier):
        return torch.load(self.root / "drugs" / f"{identifier}.pt", map_location="cpu", weights_only=True)

    @functools.lru_cache(maxsize=1024)
    def protein(self, identifier):
        return torch.load(self.root / "proteins" / f"{identifier}.pt", map_location="cpu", weights_only=True)

    def tensors(self, rows):
        return self.collate([{"protein_emb": self.protein(row["protein_id"]),
                              "drug_emb": self.drug(row["drug_id"]), "label": int(row.get("Y",0)),
                              "uniprot_id": row["protein_id"], "drug_id": row["drug_id"]} for row in rows])

    def logits(self, rows):
        batch = move_value(self.tensors(rows), self.device)
        logits = self.model(batch["protein_emb"], batch["drug_emb"],
                            batch["protein_mask"], batch["drug_mask"])
        return logits, batch["label"]

    def train_epoch(self, rows, epoch, max_batches=None):
        self.model.train(); losses = []
        for batch in ordered_batches(rows, self.batch_size, epoch, max_batches):
            self.optimizer.zero_grad(set_to_none=True)
            logits, labels = self.logits(batch)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            loss.backward(); self.optimizer.step(); losses.append(float(loss.detach()))
        return float(np.mean(losses)), len(losses)

    @torch.no_grad()
    def predict(self, rows, limit=None):
        self.model.eval(); scores = []
        for batch in sequential_batches(rows, self.batch_size, limit):
            logits, _ = self.logits(batch); scores.extend(logits.softmax(-1)[:, 1].tolist())
        return scores

class HyperAttentionDTIAdapter(Adapter):
    def __init__(self, dataset, settings, output, device):
        super().__init__(dataset, settings, output, device)
        source = SOURCES / "HyperAttentionDTI"
        os.chdir(source)
        sys.path.insert(0, str(source))

        from dataset import (
            CHARISOSMISET,
            CHARPROTSET,
            label_smiles,
            label_sequence,
        )
        from hyperparameter import hyperparameter
        from model import AttentionDTI

        self.char_smiles = CHARISOSMISET
        self.char_protein = CHARPROTSET
        self.label_smiles = label_smiles
        self.label_sequence = label_sequence

        hp = hyperparameter()
        self.model = AttentionDTI(hp).to(self.device)

        for parameter in self.model.parameters():
            if parameter.dim() > 1:
                torch.nn.init.xavier_uniform_(parameter)

        weight_parameters = []
        bias_parameters = []
        for name, parameter in self.model.named_parameters():
            if "bias" in name:
                bias_parameters.append(parameter)
            else:
                weight_parameters.append(parameter)

        self.optimizer = torch.optim.AdamW(
            [
                {
                    "params": weight_parameters,
                    "weight_decay": settings["weight_decay"],
                },
                {
                    "params": bias_parameters,
                    "weight_decay": 0.0,
                },
            ],
            lr=settings["learning_rate"],
        )

        train_size = settings["train_size"]
        steps = max(1, math.ceil(train_size / self.batch_size))
        self.scheduler = torch.optim.lr_scheduler.CyclicLR(
            self.optimizer,
            base_lr=settings["learning_rate"],
            max_lr=settings["learning_rate"] * 10,
            step_size_up=steps,
            cycle_momentum=False,
        )

        class_weights = {
            "davis_v1": [0.3, 0.7],
            "kiba_v1": [0.2, 0.8],
        }[dataset]
        self.loss_weight = (
            None
            if class_weights is None
            else torch.tensor(
                class_weights,
                dtype=torch.float32,
                device=self.device,
            )
        )

    @functools.lru_cache(maxsize=8192)
    def drug(self, identifier, smiles):
        try:
            return self.label_smiles(
                smiles,
                self.char_smiles,
                100,
            )
        except KeyError as error:
            raise ValueError(
                f"Unsupported SMILES character for {identifier}: {error}"
            ) from error

    @functools.lru_cache(maxsize=2048)
    def protein(self, identifier, sequence):
        try:
            return self.label_sequence(
                sequence,
                self.char_protein,
                1000,
            )
        except KeyError as error:
            raise ValueError(
                f"Unsupported protein character for {identifier}: {error}"
            ) from error

    def tensors(self, rows):
        drugs = np.stack([
            self.drug(row["drug_id"], row["SMILES"])
            for row in rows
        ])
        proteins = np.stack([
            self.protein(row["protein_id"], row["Protein"])
            for row in rows
        ])
        labels = [int(row.get("Y",0)) for row in rows]

        return (
            torch.as_tensor(
                drugs,
                dtype=torch.long,
                device=self.device,
            ),
            torch.as_tensor(
                proteins,
                dtype=torch.long,
                device=self.device,
            ),
            torch.as_tensor(
                labels,
                dtype=torch.long,
                device=self.device,
            ),
        )

    def logits(self, rows):
        drugs, proteins, labels = self.tensors(rows)
        return self.model(drugs, proteins), labels

    def train_epoch(self, rows, epoch, max_batches=None):
        self.model.train()
        losses = []

        for batch in ordered_batches(
            rows,
            self.batch_size,
            epoch,
            max_batches,
        ):
            self.optimizer.zero_grad(set_to_none=True)
            logits, labels = self.logits(batch)
            loss = torch.nn.functional.cross_entropy(
                logits,
                labels,
                weight=self.loss_weight,
            )
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            losses.append(float(loss.detach()))

        return float(np.mean(losses)), len(losses)

    def after_validation(self, score, epoch):
        pass

    @torch.no_grad()
    def predict(self, rows, limit=None):
        self.model.eval()
        scores = []

        for batch in sequential_batches(
            rows,
            self.batch_size,
            limit,
        ):
            logits, _ = self.logits(batch)
            scores.extend(
                logits.softmax(dim=-1)[:, 1].tolist()
            )

        return scores

def drugban_batches(rows, batch_size, seed, max_batches=None):
    order = np.random.default_rng(seed).permutation(len(rows))
    for index, batch in enumerate(training_parts(order, batch_size)):
        if max_batches is not None and index >= max_batches:
            break
        yield [rows[int(i)] for i in batch]

def fit(m,ds,tr,va,te,out):
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1,min(8,os.cpu_count() or 1)))
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cfg=read(Path(__file__).with_name('retained.json'))
    settings=dict(cfg['defaults'][m],train_size=len(tr))
    assert 'Y' not in te.columns
    device=torch.device('cuda')
    cls={'3DICE':ThreeDICEAdapter,'DrugBAN':DrugBANAdapter,'HyperAttentionDTI':HyperAttentionDTIAdapter}[m]
    adapter=cls(ds,settings,out,device)
    train,val=tr.to_dict('records'),va.to_dict('records')
    best=-math.inf
    for epoch in range(1,settings['max_epochs']+1):
        loss,count=adapter.train_epoch(train,SEED+epoch)
        ap=float(average_precision_score(va.Y.to_numpy(int),adapter.predict(val)))
        if ap>best+cfg['delta']:
            best,chosen=ap,epoch
            torch.save(adapter.model.state_dict(),out/'best.pt')
        adapter.after_validation(ap,epoch)
        snap(out,stage='validation',epoch=epoch,validation_AP=ap,chosen_epoch=chosen)
        if epoch-chosen>=cfg['patience']:break
    adapter.model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True))
    record=dict(epoch=chosen,validation_AP=best)
    frozen(out,record)
    return adapter.predict(te.to_dict('records')),record
