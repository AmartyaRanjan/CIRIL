import torch
import sys

def check_model():
    try:
        path = "CLSRIL-23.pt"
        with open("model_info.txt", "w", encoding="utf-8") as f:
            f.write(f"Loading {path}...\n")
            checkpoint = torch.load(path, map_location="cpu")
            
            if isinstance(checkpoint, dict):
                f.write(f"Top level keys: {list(checkpoint.keys())}\n")
                
                model_state = None
                if "state_dict" in checkpoint:
                    model_state = checkpoint["state_dict"]
                elif "model" in checkpoint:
                    model_state = checkpoint["model"]
                
                if model_state:
                    keys = list(model_state.keys())
                    f.write(f"\nTotal params: {len(keys)}\n")
                    f.write("First 20 keys:\n")
                    for k in keys[:20]:
                        f.write(f"{k}\n")
                    
                    # Check for specific layers
                    has_ctc = any("ctc" in k for k in keys)
                    has_head = any("head" in k for k in keys)
                    has_proj = any("proj" in k for k in keys)
                    
                    f.write(f"\nHas CTC: {has_ctc}\n")
                    f.write(f"Has Head: {has_head}\n")
                    f.write(f"Has Proj: {has_proj}\n")
                else:
                    f.write("No state_dict or model key found in top level dict.\n")
                    
            else:
                f.write(f"Checkpoint is not a dict, it is: {type(checkpoint)}\n")

    except Exception as e:
        with open("model_info.txt", "a") as f:
            f.write(f"\nError: {e}\n")

if __name__ == "__main__":
    check_model()
