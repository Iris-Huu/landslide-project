"""SMP SegFormer, random by default; never implicitly download weights."""
import hashlib
from pathlib import Path
import segmentation_models_pytorch as smp
import torch


def build_segformer(encoder='mit_b2',encoder_weights_path=None,*,pretrained_required=False,expected_sha256=None):
    if not isinstance(encoder,str) or not encoder.strip(): raise ValueError('encoder must be nonempty')
    if pretrained_required and encoder_weights_path is None: raise ValueError('Pretrained encoder weights are required')
    model=smp.Segformer(encoder_name=encoder,encoder_weights=None,in_channels=3,classes=1,activation=None,upsampling=4)
    info={'status':'not_used_random_initialization','source':None,'sha256':None}
    if encoder_weights_path is not None:
        path=Path(encoder_weights_path)
        if not path.is_file(): raise FileNotFoundError(path)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if expected_sha256 is not None and digest!=expected_sha256:raise ValueError('Encoder weight SHA256 mismatch')
        if path.suffix=='.safetensors':
            from safetensors.torch import load_file
            state=load_file(str(path),device='cpu')
        else: state=torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(state,dict):raise ValueError('Expected encoder state dict')
        excluded=sorted(k for k in state if k in ('head.weight','head.bias'))
        state={k:v for k,v in state.items() if k not in excluded}
        expected=model.encoder.state_dict();missing=sorted(set(expected)-set(state));extra=sorted(set(state)-set(expected))
        if missing or extra:raise ValueError(f'Encoder keys mismatch: missing={missing}, unexpected={extra}')
        # SMP's MixVisionTransformerEncoder overrides load_state_dict without a
        # strict argument and silently removes classifier keys; bypass that
        # override only after explicitly checking the complete encoder mapping.
        torch.nn.Module.load_state_dict(model.encoder,state,strict=True)
        unequal=[k for k,v in model.encoder.state_dict().items() if not torch.equal(v,state[k])]
        if unequal:raise ValueError(f'Encoder values differ after loading: {unequal}')
        info={'status':'local_encoder_state_dict','source':str(path.resolve()),'sha256':digest,
              'missing_keys':missing,'unexpected_keys':extra,'excluded_classifier_keys':excluded,
              'verified_equal_weight_keys':len(state),'all_encoder_values_match':True}
    return model,info
