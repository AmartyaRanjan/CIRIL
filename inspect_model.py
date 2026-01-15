import torch
import sys

try:
    path = "CLSRIL-23.pt"
    print(f"Loading {path}...")
    checkpoint = torch.load(path, map_location="cpu")
    
    if isinstance(checkpoint, dict):
        print("Checkpoint is a dictionary. Keys:")
        print(checkpoint.keys())
        if "state_dict" in checkpoint:
            print("\nState Dict Keys Sample:")
            keys = list(checkpoint["state_dict"].keys())
            print(keys[:10])
            
            # Check for head
            has_head = any("lm_head" in k or "proj" in k for k in keys)
            print(f"\nPossible ASR head detected: {has_head}")
            
    else:
        print(f"Checkpoint object type: {type(checkpoint)}")
        print(checkpoint)

except Exception as e:
    print(f"Error loading model: {e}")
