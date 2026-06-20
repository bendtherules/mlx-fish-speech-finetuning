import math
import re
import mlx.core as mx
import mlx.nn as nn

def get_linear_dims(module: nn.Module) -> tuple[int, int]:
    if isinstance(module, nn.Linear):
        out_features, in_features = module.weight.shape
    elif isinstance(module, nn.QuantizedLinear):
        out_features, in_features = module.weight.shape
        in_features = (in_features * 32) // module.bits
    else:
        raise ValueError(f"Unsupported module type: {type(module)}")
    return out_features, in_features

class LoRALinear(nn.Module):
    def __init__(
        self,
        base_linear: nn.Module,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.base_linear = base_linear
        self.r = r
        self.alpha = alpha
        self.scale = alpha / r
        
        # Freeze base linear layer
        self.base_linear.freeze()
        
        # Target dimensions
        out_features, in_features = get_linear_dims(base_linear)
        
        # Determine baseline layer dtype (from weight or scales)
        if hasattr(base_linear, "scales"):
            dtype = base_linear.scales.dtype
        elif hasattr(base_linear, "weight"):
            dtype = base_linear.weight.dtype
        else:
            dtype = mx.float32
            
        # Initialize LoRA weights with matching dtype and shapes to avoid transposes
        std = 1.0 / math.sqrt(in_features)
        self.lora_a = mx.random.normal(shape=(r, in_features), scale=std, dtype=dtype)
        self.lora_b = mx.zeros((out_features, r), dtype=dtype)
        
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else lambda x: x

    def __call__(self, x: mx.array) -> mx.array:
        base_out = self.base_linear(x)
        lora_out = (self.dropout(x) @ self.lora_a.T) @ self.lora_b.T
        return base_out + (self.scale * lora_out).astype(base_out.dtype)

def replace_linear_with_lora(
    model: nn.Module,
    r: int,
    alpha: float,
    target_modules: list[str],
    dropout: float = 0.0,
    verbose: bool = False,
) -> int:
    """
    Finds and replaces target linear layers with LoRALinear wrappers.
    Returns the number of layers wrapped.
    """
    wrapped = 0
    for path, module in list(model.named_modules()):
        is_target = False
        if isinstance(module, (nn.Linear, nn.QuantizedLinear)):
            for pattern in target_modules:
                regex_pattern = "^" + pattern.replace(".", r"\.").replace("*", ".*") + "$"
                if re.match(regex_pattern, path):
                    is_target = True
                    break

        if is_target:
            parts = path.split(".")
            parent = model
            for part in parts[:-1]:
                if part.isdigit():
                    parent = parent[int(part)]
                else:
                    parent = getattr(parent, part)

            attr_name = parts[-1]
            lora_layer = LoRALinear(module, r=r, alpha=alpha, dropout=dropout)
            setattr(parent, attr_name, lora_layer)
            wrapped += 1
            if verbose:
                print(f"[LoRA] Wrapped layer: {path}")
    return wrapped

def get_lora_parameters(model: nn.Module) -> dict:
    """
    Extracts only the LoRA parameters (lora_a, lora_b) from the model.
    """
    from mlx.utils import tree_flatten
    lora_params = {}
    for name, param in tree_flatten(model.trainable_parameters()):
        if "lora_a" in name or "lora_b" in name:
            lora_params[name] = param
    return lora_params
