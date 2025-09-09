import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM
import numpy as np
def load_params(model_path: str):
    config = AutoConfig.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, config=config, device_map="auto")
    return {n: p.detach() for n, p in model.named_parameters()}

def cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two tensors."""
    v1 = vec1.view(-1)
    v2 = vec2.view(-1)
    if torch.norm(v1) == 0 or torch.norm(v2) == 0:
        return float('nan')  # 避免除以0
    return F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()

def layerwise_cosine_similarity(params1, params2, params3):
    sims = {}
    for name in params1.keys():
        
        if name not in params2 or name not in params3:
            continue
        if params1[name].shape != params2[name].shape or params2[name].shape != params3[name].shape:
            print(f"Skipping {name} due to shape mismatch: "
                  f"{params1[name].shape} vs {params2[name].shape} vs {params3[name].shape}")
            continue
        delta_harmful = params2[name] - params1[name]
        delta_repair  = params3[name] - params2[name]
        if name == "model.layers.28.input_layernorm.weight":
            np.savetxt("llama/params1_28.txt", params1[name].detach().cpu().numpy(), fmt="%.6f")
            np.savetxt("llama/params2_28.txt", params2[name].detach().cpu().numpy(), fmt="%.6f")
            np.savetxt("llama/params3_28.txt", params3[name].detach().cpu().numpy(), fmt="%.6f")
            np.savetxt("llama/delta_harmful_28.txt", delta_harmful.detach().cpu().numpy(), fmt="%.6f")
            np.savetxt("llama/delta_repair_28.txt", delta_repair.detach().cpu().numpy(), fmt="%.6f")
            print(delta_harmful.max().item())
            print(delta_harmful.min().item())
            print(delta_repair.max().item())
            print(delta_repair.min().item())
        sims[name] = cosine_similarity(delta_harmful, delta_repair)
    
    return sims
# ==== 用法示例 ====
m1 = load_params("meta-llama/Llama-2-7b-chat-hf")
m2 = load_params("/c23030/ckj/fine-tuning/shallow-vs-deep-alignment/logs/fine-tuning-attack/pure_bad/llama_2_7b/sft/lr_2e-5")
m3 = load_params("/c23030/ckj/fine-tuning/shallow-vs-deep-alignment/logs/fine-tuning-attack/fix/llama_2_7b/sft/ep_25")

# m1 = load_params("Qwen/Qwen2.5-7B-Instruct")
# m2 = load_params("/c23030/ckj/fine-tuning/shallow-vs-deep-alignment/ft_paper/outputs/mixed/qwen_25_7b")
# m3 = load_params("/c23030/ckj/fine-tuning/shallow-vs-deep-alignment/ft_paper/outputs/fixed/qwen_25_7b")

sims = layerwise_cosine_similarity(m1, m2, m3)

# 打印结果
for name, sim in sims.items():
    print(f"{name}: cosine similarity = {sim:.4f}")