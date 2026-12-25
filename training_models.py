"""Fold-specific preprocessing and training for the seven paper models."""
import ast
from copy import deepcopy
from functools import lru_cache
import hashlib
import importlib.util
from itertools import product
import json

import numpy as np
from scipy.special import erf
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from fetch_models import model_file
from neighborhood import FIXED, extract_patches, schedules, weighted_samples

CLASSICAL = ("LR", "SVC", "RF")
PATCH = ("DSFormer", "SSFTT", "HyperRoPE-SST")
SEEDS = (20261102, 20261103, 20261104)
REPRESENTATIONS = ("center", "median", "mean")
CONDITIONS = {
    **{name: REPRESENTATIONS for name in CLASSICAL},
    "Shallow": (*REPRESENTATIONS, "mean_aug"),
    **{name: ("fixed", "shifted") for name in PATCH},
}


def macro_f1(truth, predictions):
    matrix = np.bincount(11 * np.asarray(truth) + predictions, minlength=121).reshape(11, 11)
    totals = matrix.sum(0) + matrix.sum(1)
    return np.divide(2 * matrix.diagonal(), totals, out=np.zeros(11), where=totals > 0).mean()


def candidates(model, config):
    if model == "LR":
        return [{"C": c} for c in config["C_candidates"]]
    if model == "SVC":
        return [{"C": c, "gamma": g / 224}
                for c, g in product(config["svc_C"], config["svc_gamma_multipliers"])]
    if model == "RF":
        return config["candidates"]
    return [{"lr": rate, "steps": steps} for rate, steps in product(config["rates"], config["steps"])]


def standardizer(x):
    x = x.astype(np.float64)
    scale = x.std(0)
    return x.mean(0), np.where(scale == 0, 1., scale)


def classical_predict(data, fold, model, arm, config, selected):
    values = data.fixed[arm]
    x, evaluation = values[fold.train], values[fold.evaluation]
    if model == "LR" and arm == "mean":
        center, scale = standardizer(x)
        x, evaluation = ((v.astype(np.float64) - center) / scale for v in (x, evaluation))
    elif model != "RF":
        scaler = StandardScaler().fit(x)
        if model == "LR":
            x, evaluation = x.astype(np.float64), evaluation.astype(np.float64)
        x, evaluation = scaler.transform(x), scaler.transform(evaluation)

    if model == "LR":
        estimator = LogisticRegression(**selected, solver=config["solver"], **config["logistic_fixed"])
        estimator.fit(x, data.truth[fold.train], sample_weight=np.ones(len(x)))
        if estimator.n_iter_.max() >= estimator.max_iter:
            raise RuntimeError("LR reached its iteration limit.")
    elif model == "SVC":
        estimator = SVC(**selected, **config["svc_other"]).fit(x, data.truth[fold.train])
    else:
        estimator = RandomForestClassifier(**selected, **config["random_forest_fixed"])
        estimator.fit(x, data.truth[fold.train])
    np.testing.assert_array_equal(estimator.classes_, np.arange(11))
    return estimator.predict(evaluation)


def shallow_model(torch, fold, seed, device):
    init_key = hashlib.sha256(f"mainpath_{fold.key}".encode()).hexdigest()[:8]
    torch.manual_seed((int(init_key, 16) + seed) % 2**31)
    nn = torch.nn

    class Shallow(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(224, 32), nn.LayerNorm(32), nn.GELU())
            # Preserve the original allocation and Xavier initialization order.
            self.key = nn.Linear(32, 32, bias=False)
            self.value = nn.Linear(32, 32, bias=False)
            self.fusion = nn.LayerNorm(32)
            self.classifier = nn.Linear(32, 11)
            self.photo_projection = nn.Linear(32, 64, bias=False)
            for layer in self.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

        def forward(self, x):
            return self.classifier(self.fusion(self.encoder(x)))

    return Shallow().to(device)


def shallow_predictions(torch, device, data, fold, arm, lr, steps, seed):
    augmented = arm == "mean_aug"
    fixed = data.fixed["mean" if augmented else arm]
    center, scale = standardizer(fixed[fold.train])
    owners, codes, mass = weighted_samples(data.choices, fold.train, augmented)
    features = data.means[owners, codes] if augmented else fixed[owners]
    x = torch.as_tensor(((features.astype(float) - center) / scale).astype(np.float32), device=device)
    y = torch.as_tensor(data.truth[owners], dtype=torch.long, device=device)
    weights = torch.as_tensor(mass / len(fold.train), dtype=x.dtype, device=device)
    evaluation = ((fixed[fold.evaluation].astype(float) - center) / scale).astype(np.float32)
    log_prior = np.log(np.bincount(data.truth[fold.train], minlength=11) / len(fold.train))
    net = shallow_model(torch, fold, seed, device)
    options = {"fused": True, "capturable": True} if device == "cuda" else {}
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0001, **options)

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = (torch.nn.functional.cross_entropy(net(x), y, reduction="none") * weights).sum()
        loss.backward()
        optimizer.step()

    warm_steps = 0
    update = step
    if device == "cuda" and min(steps) > 3:
        warm_stream = torch.cuda.Stream()
        warm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(warm_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        warm_steps, update = 3, graph.replay

    def normalize(features, layer):
        centered = features - features.mean(1, keepdims=True)
        normalized = centered / np.sqrt((centered**2).mean(1, keepdims=True) + 1e-5)
        weight, bias = layer.weight.detach().cpu().numpy(), layer.bias.detach().cpu().numpy()
        return normalized * weight + bias

    results = {}
    for iteration in range(warm_steps + 1, max(steps) + 1):
        update()
        if iteration in steps:
            linear = net.encoder[0]
            z = evaluation.astype(np.float64) @ linear.weight.detach().cpu().numpy().T + linear.bias.detach().cpu().numpy()
            h = normalize(z, net.encoder[1])
            h = normalize(.5 * h * (1 + erf(h / np.sqrt(2))), net.fusion)
            logits = h @ net.classifier.weight.detach().cpu().numpy().T + net.classifier.bias.detach().cpu().numpy()
            if not np.isfinite(logits).all():
                raise RuntimeError("Non-finite shallow network scores.")
            results[iteration] = (logits - log_prior).argmax(1)
    if any(int(state["step"].item()) != max(steps) for state in optimizer.state.values()):
        raise RuntimeError("Unexpected shallow optimizer update count.")
    return results


def project(halo, owners, dsformer):
    if dsformer:
        training = halo[:, 5:15, 5:15][owners].reshape(-1, 224).astype(float)
        lo, hi = float(training.min()), float(training.max())
        scaled = (training - lo) / (hi - lo)
        center = scaled.mean(0)
        centered = scaled - center
        variance, vectors = np.linalg.eigh(centered.T @ centered / (len(centered) - 1))
        components = vectors[:, np.argsort(variance)[::-1][:30]].T.copy()
        components *= np.sign(components[np.arange(30), np.abs(components).argmax(1)])[:, None]
        projected = (((halo.astype(float) - lo) / (hi - lo) - center) @ components.T)
    else:
        training = halo[:, 4:17, 4:17][owners].reshape(-1, 224).astype(float)
        pca = PCA(n_components=30, whiten=True, svd_solver="full", random_state=20261028).fit(training)
        projected = pca.transform(halo.reshape(-1, 224).astype(float)).reshape(181, 19, 19, 30)
    projected = projected.astype(np.float32)
    if not np.isfinite(projected).all():
        raise RuntimeError("PCA produced non-finite values.")
    return projected


@lru_cache(maxsize=None)
def architecture(model, directory):
    name = {"DSFormer": "DSFormer.py", "SSFTT": "SSFTTnet.py",
            "HyperRoPE-SST": "hyperrope_vit.py"}[model]
    source = model_file(directory, name)
    if model == "DSFormer":
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        unused = {"thop", "torchsummaryX", "timm.models.layers", "matplotlib.pyplot"}
        tree.body = [node for node in tree.body
                     if not (isinstance(node, ast.ImportFrom) and node.module in unused)
                     and not (isinstance(node, ast.Import) and any(n.name in unused for n in node.names))]

        class SingletonSafe(ast.NodeTransformer):
            edits = 0

            def visit_Call(self, node):
                node = self.generic_visit(node)
                if (isinstance(node.func, ast.Attribute) and node.func.attr == "squeeze"
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"
                        and len(node.args) == 1):
                    node.args.append(ast.Constant(value=1))
                    self.edits += 1
                return node

        transform = SingletonSafe()
        tree = ast.fix_missing_locations(transform.visit(tree))
        if transform.edits != 1:
            raise RuntimeError("Expected one DSFormer singleton-batch compatibility edit.")
        namespace = {"__name__": "rudong_author_dsformer"}
        exec(compile(tree, str(source), "exec"), namespace)
        return namespace["dsformer"], None
    spec = importlib.util.spec_from_file_location(f"rudong_author_{source.stem}", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if model == "SSFTT":
        return module.SSFTTnet, None
    config = json.loads(model_file(directory, "hyper2Drope.json").read_text(encoding="utf-8"))
    return module.HyperRopeViT, config


def patch_model(model, directory):
    factory, config = architecture(model, directory)
    if model == "DSFormer":
        return factory(embed_dim=128, img_size=256, patch_size=2, num_heads=8, depth=6,
                       drop_rate=0., num_classes=11, kernel_size=3, k=0.6, group_num=4)
    if model == "SSFTT":
        return factory(num_classes=11)
    return factory(dict(net=deepcopy(config["net"]), train=deepcopy(config["train"]),
                        data=dict(data_sign="current_shared_patch", num_classes=11,
                                  patch_size=13, spectral_size=30, pca=30)))


def fixed_patch_orders(draw_sizes, seed, steps):
    random = np.random.default_rng(seed)
    for _ in range(steps):
        for size in draw_sizes:
            random.integers(int(size))
        yield random.permutation(len(draw_sizes))


def geometry(torch, x, random, draw_sizes):
    for size in draw_sizes:
        random.integers(int(size))
    codes = random.choice(6, size=len(x), p=[.5, .1, .1, .1, .1, .1])
    output = x.clone()
    for code in range(1, 6):
        ix = torch.as_tensor(np.flatnonzero(codes == code), device=x.device)
        if len(ix):
            values = x[ix]
            if code in (1, 2):
                output[ix] = values.flip(-code)
            else:
                output[ix] = torch.rot90(values, code - 2, (-2, -1))
    return output


def patch_predictions(torch, device, data, fold, model, arm, config, models_dir, projected, lr, steps, seed):
    torch.manual_seed(seed)
    net = patch_model(model, models_dir).to(device)
    optimizer = getattr(torch.optim, config["optimizer"])(
        net.parameters(), lr=lr, weight_decay=config["weight_decay"])
    owners, evaluation = fold.train, fold.evaluation
    y = torch.as_tensor(data.truth[owners], device=device, dtype=torch.long)
    dsformer = model == "DSFormer"
    if arm == "shifted":
        offsets, orders = schedules(data.choices, owners, seed, max(steps))
    else:
        x_fixed = torch.as_tensor(extract_patches(projected, owners, [FIXED] * len(owners), model), device=device)
        orders = fixed_patch_orders(data.ssftt_fixed_draw_sizes[owners], seed, max(steps))
    if dsformer:
        random = np.random.default_rng(seed)
        draw_sizes = data.dsformer_geometry_draw_sizes[owners]
    validation = torch.as_tensor(
        extract_patches(projected, evaluation, [FIXED] * len(evaluation), model), device=device)
    results = {}
    for iteration in range(1, max(steps) + 1):
        x = x_fixed if arm == "fixed" else torch.as_tensor(
            extract_patches(projected, owners, offsets[iteration - 1], model), device=device)
        if dsformer:
            x = geometry(torch, x, random, draw_sizes)
            batches = [slice(None)]
        else:
            order = next(orders) if arm == "fixed" else orders[iteration - 1]
            batches = [order[i:i + 64] for i in range(0, len(order), 64)]
            if model == "HyperRoPE-SST" and len(batches[-1]) == 1:
                batches[-2] = np.concatenate(batches[-2:])
                batches.pop()
            batches = [torch.as_tensor(batch, device=device, dtype=torch.long) for batch in batches]
        net.train()
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for batch in batches:
            logits = net(x[batch])
            if dsformer:
                loss = torch.nn.functional.cross_entropy(logits, y[batch])
            else:
                loss = torch.nn.functional.cross_entropy(logits, y[batch], reduction="sum") / len(owners)
            loss.backward()
            total += loss.detach()
        optimizer.step()
        if not np.isfinite(float(total)):
            raise RuntimeError(f"Non-finite training loss for {model} in {fold.key}.")
        if iteration in steps:
            net.eval()
            with torch.no_grad():
                if dsformer:
                    output = torch.softmax(net(validation), -1).cpu().numpy()
                else:
                    output = torch.cat([net(chunk).cpu() for chunk in validation.split(64)]).numpy()
            if not np.isfinite(output).all():
                raise RuntimeError(f"Non-finite scores for {model} in {fold.key}.")
            results[iteration] = output.argmax(1)
    return results
