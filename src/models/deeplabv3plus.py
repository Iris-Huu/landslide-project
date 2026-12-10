"""DeepLabV3+ via segmentation-models-pytorch, with no implicit weight downloads."""
import hashlib
from pathlib import Path
import torch
import segmentation_models_pytorch as smp


def build_deeplabv3plus(encoder='resnet18', encoder_weights_path=None):
    """Return model and weight provenance. Optional path is a trusted encoder-only state dict.

    The caller is responsible for licensing and provenance of any local weights.
    No built-in pretrained weights are requested or downloaded.
    """
    if not isinstance(encoder, str) or not encoder.strip():
        raise ValueError('encoder must be a nonempty SMP encoder name')
    model=smp.DeepLabV3Plus(encoder_name=encoder, encoder_weights=None,
                            in_channels=3, classes=1, activation=None,
                            encoder_output_stride=16, decoder_atrous_rates=(12,24,36))
    provenance={'status':'not_used_random_initialization','source':None,'sha256':None}
    if encoder_weights_path is not None:
        path=Path(encoder_weights_path)
        if not path.is_file(): raise FileNotFoundError(path)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        state=torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(state, dict): raise ValueError('Expected encoder state dict')
        # TorchVision classification weights carry a classifier which is not part
        # of the SMP encoder. No other unexpected or missing key is accepted.
        excluded=sorted(k for k in state if k in ('fc.weight','fc.bias'))
        state={k:v for k,v in state.items() if k not in excluded}
        expected=model.encoder.state_dict()
        missing=sorted(set(expected)-set(state))
        missing_in_original=missing.copy()
        unexpected=sorted(set(state)-set(expected))
        initialized_buffers=[]
        # Official torchvision V1 predates BatchNorm's num_batches_tracked.
        # Only this exact published file may have the complete set filled with
        # zeros; learned parameters and running mean/variance may not be absent.
        counters=sorted(k for k in expected if k.endswith('.num_batches_tracked'))
        if (encoder == 'resnet50' and
            digest == '0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a' and
            missing == counters and not unexpected):
            initialized_buffers=missing
            state.update({k:torch.zeros_like(expected[k]) for k in initialized_buffers})
            missing=[]
        if missing or unexpected:
            raise ValueError(f'Encoder keys mismatch: missing={missing}, unexpected={unexpected}')
        model.encoder.load_state_dict(state,strict=True)
        unequal=[k for k,v in model.encoder.state_dict().items() if not torch.equal(v,state[k])]
        if unequal: raise ValueError(f'Encoder values differ after loading: {unequal}')
        provenance={'status':'local_encoder_state_dict','source':str(path.resolve()),
                    'sha256':digest,
                    'missing_keys':missing,'unexpected_keys':unexpected,
                    'missing_keys_in_original_file':missing_in_original,
                    'excluded_classifier_keys':excluded,
                    'initialized_zero_batchnorm_counters':initialized_buffers,
                    'verified_equal_weight_keys':len(state)-len(initialized_buffers),
                    'verified_zero_batchnorm_counters':len(initialized_buffers),
                    'all_encoder_values_match':True}
    return model, provenance
