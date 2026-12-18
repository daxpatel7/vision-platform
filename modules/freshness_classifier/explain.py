import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image
from torchvision import transforms


def explain_state(classifier, image, alpha=0.45):
    """Grad-CAM for the fresh/rotten head: highlights the regions that pushed the model towards its answer."""
    net = classifier.net
    display = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])(image.convert("RGB"))
    x = classifier.tf(image.convert("RGB")).unsqueeze(0)
    with torch.enable_grad():
        fmap = net.features(x)
        fmap.retain_grad()
        logits = net.state_head(net.pool(fmap).flatten(1))
        logits[0, int(logits.argmax(1))].backward()
    weights = fmap.grad[0].mean(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * fmap[0].detach()).sum(0))
    if float(cam.max()) > 0:
        cam = cam / cam.max()
    net.zero_grad(set_to_none=True)
    cam_img = Image.fromarray((cam.numpy() * 255).astype(np.uint8)).resize(display.size, Image.BILINEAR)
    heat = (colormaps["jet"](np.asarray(cam_img) / 255.0)[..., :3] * 255).astype(np.uint8)
    return Image.blend(display, Image.fromarray(heat), alpha)
