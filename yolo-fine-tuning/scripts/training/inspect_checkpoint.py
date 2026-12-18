from ultralytics import YOLO
from pathlib import Path

model = YOLO("weights/best-3.pt")

# Print model info
print("=" * 80)
print("MODEL CONFIGURATION FROM best.pt")
print("=" * 80)
print(f"\nModel names (classes):")
if hasattr(model, 'names'):
    for idx, name in model.names.items():
        print(f"  {idx}: {name}")
else:
    print("  No names attribute found")

print(f"\nModel yaml:")
print(model.model_yaml if hasattr(model, 'model_yaml') else "Not available")

# Check the actual model structure
print(f"\nNumber of output classes: {model.model.nc if hasattr(model.model, 'nc') else 'Unknown'}")
