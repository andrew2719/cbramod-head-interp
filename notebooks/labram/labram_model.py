"""LaBraM-Base for PhysioNet-MI: the official LaBraM encoder (unmodified source at a pinned commit) feeding CBraMod's
'all_patch_reps' classifier, as the CBraMod authors recommend for LaBraM (github.com/wjq-learning/CBraMod/issues/1).

Used by LaBraM_MI_finetune.ipynb and by later analyses that load the fine-tuned checkpoint (load_finetuned)."""
import ast
import collections.abc
import hashlib
import importlib.util
import itertools
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.dont_write_bytecode = True       # keep the official checkouts free of __pycache__ (as notebooks 04-07)

LABRAM_COMMIT = 'c431221e6cfd23dbfa9950e0180682fb322b0548'      # github.com/935963004/LaBraM (2025-09-29)
PRETRAINED_SHA256 = '7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c'   # its checkpoints/labram-base.pth
# labram_base_patch200_200 with the flags of LaBraM's official fine-tuning command (README: --abs_pos_emb
# --disable_rel_pos_bias --disable_qkv_bias; layer scale 0.1 and drop_path 0.1 are its defaults; no other dropout).
# num_classes=0 removes LaBraM's own head; use_mean_pooling=False (LaBraM's --use_cls) keeps the pretrained final
# LayerNorm on every token instead of a new, untrained fc_norm.
BACKBONE_KWARGS = dict(num_classes=0, use_abs_pos_emb=True, use_rel_pos_bias=False, qkv_bias=False, init_values=0.1,
                       use_mean_pooling=False, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.1)
PRETRAINING_ONLY_KEYS = {'mask_token', 'lm_head.weight', 'lm_head.bias'}   # student tensors used only for pretraining


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _timm_stub():
    """The four helpers modeling_finetune.py imports from timm, copied from timm 0.4.12 (LaBraM's pinned version).
    timm is not installed in our environments (and needs torchvision, which the Explorer env does not have)."""
    def drop_path(x, drop_prob: float = 0., training: bool = False):        # timm/models/layers/drop.py
        if drop_prob == 0. or not training:
            return x
        keep_prob = 1 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor

    def to_2tuple(x):                                                       # timm/models/layers/helpers.py
        return x if isinstance(x, collections.abc.Iterable) else tuple(itertools.repeat(x, 2))

    def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):               # timm/models/layers/weight_init.py
        def norm_cdf(v):
            return (1. + math.erf(v / math.sqrt(2.))) / 2.
        with torch.no_grad():
            lo, hi = norm_cdf((a - mean) / std), norm_cdf((b - mean) / std)
            tensor.uniform_(2 * lo - 1, 2 * hi - 1)
            tensor.erfinv_()
            tensor.mul_(std * math.sqrt(2.))
            tensor.add_(mean)
            tensor.clamp_(min=a, max=b)
            return tensor

    layers = types.ModuleType('timm.models.layers')
    layers.drop_path, layers.to_2tuple, layers.trunc_normal_ = drop_path, to_2tuple, trunc_normal_
    registry = types.ModuleType('timm.models.registry')
    registry.register_model = lambda fn: fn
    timm, models = types.ModuleType('timm'), types.ModuleType('timm.models')
    timm.models, models.layers, models.registry = models, layers, registry
    return {'timm': timm, 'timm.models': models, 'timm.models.layers': layers, 'timm.models.registry': registry}


def load_official_labram(labram_src):
    """Import the official modeling_finetune.py unmodified. The timm stub is in sys.modules only during this import, and
    the LaBraM folder is never put on sys.path (its utils.py would shadow CBraMod's utils package)."""
    stub = _timm_stub()
    saved = {name: sys.modules.get(name) for name in stub}
    sys.modules.update(stub)
    try:
        spec = importlib.util.spec_from_file_location('labram_modeling_finetune', Path(labram_src) / 'modeling_finetune.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return module


def _list_literal(path, name):
    """A module-level list assignment, read with ast (the file is not imported)."""
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f'{name} not found in {path}')


def channel_mapping(cbramod_src, labram_src):
    """Stored channel order -> LaBraM electrode ids. The stored order is selected_channels of the official CBraMod
    preprocessing_physio.py (raw.pick_channels(selected_channels, ordered=True)); the ids follow LaBraM's
    utils.get_input_chans: [0 for the cls token] + [standard_1020.index(name) + 1 for each channel]."""
    edf_labels = _list_literal(Path(cbramod_src) / 'preprocessing' / 'preprocessing_physio.py', 'selected_channels')
    standard_1020 = _list_literal(Path(labram_src) / 'utils.py', 'standard_1020')
    names = [label.strip('.').upper() for label in edf_labels]       # 'Fc5.' -> 'FC5', 'Fp1.' -> 'FP1', 'Iz..' -> 'IZ'
    return edf_labels, names, [0] + [standard_1020.index(n) + 1 for n in names]


class LaBraMMI(nn.Module):
    """x [B, 64, 4, 200] in 0.1 mV -> LaBraM patch tokens [B, 256, 200] (channel-major, cls token dropped, after the
    pretrained final norm) -> [B, 64, 4, 200], the shape of CBraMod's backbone output -> CBraMod's classifier -> 4 logits."""

    def __init__(self, backbone, classifier, input_chans):
        super().__init__()
        self.backbone, self.classifier, self.input_chans = backbone, classifier, list(input_chans)

    def forward(self, x):
        b, c, s, _ = x.shape
        tokens = self.backbone.forward_features(x, input_chans=self.input_chans, return_patch_tokens=True)
        return self.classifier(tokens.reshape(b, c, s, -1))


def cbramod_classifier(cbramod_src, num_classes=4, dropout=0.1):
    """CBraMod's PhysioNet-MI 'all_patch_reps' head (51200 -> 800 -> 200 -> 4, ELU, dropout), built by the official Model
    class of models/model_for_physio.py; the randomly initialised CBraMod backbone that Model also builds is discarded."""
    if str(cbramod_src) not in sys.path:
        sys.path.insert(0, str(cbramod_src))
    from models.model_for_physio import Model
    params = SimpleNamespace(use_pretrained_weights=False, cuda=0, classifier='all_patch_reps',
                             num_of_classes=num_classes, dropout=dropout)
    return Model(params).classifier


def build_model(labram, cbramod_src, input_chans):
    return LaBraMMI(labram.labram_base_patch200_200(**BACKBONE_KWARGS), cbramod_classifier(cbramod_src), input_chans)


def pretrained_backbone_state(path):
    """The pretrained LaBraM-Base encoder: the 'student.' tensors of the official checkpoint with that prefix removed, as
    run_class_finetuning.py does. The file also holds the pretraining optimizer state and an argparse.Namespace, which
    torch.load(weights_only=True) rejects, so it is unpickled only after its SHA-256 matches the official file (whose
    pickle references nothing but tensors, OrderedDict, argparse.Namespace and NumPy scalars)."""
    digest = sha256_file(path)
    if digest != PRETRAINED_SHA256:
        raise ValueError(f'{path}: SHA-256 {digest} is not the official labram-base.pth')
    state = torch.load(path, map_location='cpu', weights_only=False)['model']
    return {k[len('student.'):]: v for k, v in state.items() if k.startswith('student.')}


def load_finetuned(checkpoint, labram_src, cbramod_src, device='cpu'):
    """The fine-tuned model from its saved state dict (strict, weights_only), in eval mode."""
    input_chans = channel_mapping(cbramod_src, labram_src)[2]
    model = build_model(load_official_labram(labram_src), cbramod_src, input_chans)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    return model.to(device).eval()
