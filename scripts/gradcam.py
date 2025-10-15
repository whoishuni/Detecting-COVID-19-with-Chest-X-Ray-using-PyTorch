import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms

class GradCam:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_layers()

    def hook_layers(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def get_cam_weights(self, grads):
        return torch.mean(grads, dim=(2, 3), keepdim=True)

    def forward(self, x):
        return self.model(x)

    def __call__(self, x, index=None):
        output = self.forward(x)
        if index is None:
            index = torch.argmax(output).item()

        one_hot = torch.zeros((1, output.size()[-1]), dtype=torch.float32)
        one_hot[0][index] = 1
        one_hot = one_hot.to(x.device)

        self.model.zero_grad()
        output.backward(gradient=one_hot, retain_graph=True)

        pooled_gradients = self.get_cam_weights(self.gradients)
        activations = self.activations

        for i in range(pooled_gradients.size(0)):
            activations[i, :, :, :] *= pooled_gradients[i, :, :, :]

        heatmap = torch.mean(activations, dim=1).squeeze()
        heatmap = np.maximum(heatmap.cpu(), 0)
        heatmap /= torch.max(heatmap)
        return heatmap.numpy()

def show_cam_on_image(img, mask, save_path):
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = np.float32(heatmap) / 255
    cam = heatmap + np.float32(img)
    cam = cam / np.max(cam)

    plt.imshow(cam)
    plt.axis('off')
    plt.savefig(save_path, dpi=300)
    plt.close()

def generate_gradcam_visualizations(model, dataloader, device, class_to_idx, num_images=5):
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    model.eval()

    images, labels = next(iter(dataloader))
    images = images[:num_images]

    grad_cam = GradCam(model=model, target_layer=model.layer4[-1])

    for i in range(num_images):
        img_tensor = images[i].unsqueeze(0).to(device)

        inv_normalize = transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        )
        img_vis = inv_normalize(images[i]).permute(1, 2, 0).numpy()

        mask = grad_cam(img_tensor)

        save_path = f"results/gradcam_{idx_to_class[labels[i].item()]}_{i}.png"
        show_cam_on_image(img_vis, mask, save_path)