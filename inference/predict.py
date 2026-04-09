import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
sys.path.append(str(Path.cwd()))
from models.spp_maskrcnn import create_model
from data_processing.fits_loader import FITSLoader, AstronomicalNormalizer

def predict(image_path, checkpoint_path, device='cuda'):
    model = create_model(num_classes=2, use_spp=True)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()

    loader = FITSLoader()
    normalizer = AstronomicalNormalizer(method='arcsinh')
    image, meta = loader.load(image_path)
    normalizer.fit(image)
    norm_img = normalizer.normalize(image)

    input_tensor = torch.from_numpy(norm_img).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        predictions = model(input_tensor)

    return predictions[0], norm_img

if __name__ == '__main__':
    # Example usage
    pred, img = predict('data/raw_fits/synthetic.fits', 'checkpoints/best.pth', device='cpu')
    print(f"Detected {len(pred['boxes'])} objects")

