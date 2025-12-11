import os
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.v2 as v2
import matplotlib.pyplot as plt
from datasets import Dataset
from PIL import Image
from torch.utils.data import Dataset
from torch.optim import Adam
from transformers import SamProcessor, SamModel
from sklearn.model_selection import train_test_split

def load_model (model_weights = None):
    model = SamModel.from_pretrained("facebook/sam-vit-base")
    for name, param in model.named_parameters():
        if name.startswith("vision_encoder") or name.startswith("prompt_encoder"):
            param.requires_grad_(False)

    model.to(device)
    if model_weights:
        state_dict = torch.load(model_weights, map_location=device)
        model.load_state_dict(state_dict)
    model.eval()
    return model

def predict (pixel_values, input_boxes, gt_mask, model):
    with torch.no_grad():
        outputs = model(
            pixel_values=pixel_values,
            input_boxes=input_boxes,
            multimask_output=False
        )

    pred_mask_logits = outputs.pred_masks.squeeze(1) 
    pred_mask_prob = torch.sigmoid(pred_mask_logits).cpu().numpy()
    pred_mask = (pred_mask_prob > 0.5).astype(np.uint8).squeeze()
    return pred_mask

def visualize (idx, sample, dataset_name):
    pixel_values = sample["pixel_values"].unsqueeze(0).to(device)
    input_boxes = sample["input_boxes"].unsqueeze(0).to(dtype=torch.float32, device=device)
    gt_mask = sample["ground_truth_mask"].squeeze()
    img = sample["pixel_values"].permute(1, 2, 0).cpu().numpy()
    img = (img - img.min()) / (img.max() - img.min())

    model = load_model()
    pred_mask_vanila =  predict(pixel_values, input_boxes, gt_mask, model)
    model = load_model(f"sam_finetuned_{dataset_name}.pth")
    pred_mask_finetuned =  predict(pixel_values, input_boxes, gt_mask, model)
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 4, 1)
    plt.imshow(img)
    plt.title(f"{dataset_name}-{idx}")
    plt.axis("off")
    plt.subplot(1, 4, 2)
    plt.imshow(gt_mask, cmap="gray")
    plt.title("Ground Truth Mask")
    plt.axis("off")
    plt.subplot(1, 4, 3)
    plt.imshow(pred_mask_vanila, cmap="jet", alpha=0.8)
    plt.title("Vanila Prediction")
    plt.axis("off")
    plt.subplot(1, 4, 4)
    plt.imshow(pred_mask_finetuned, cmap="jet", alpha=0.8)
    plt.title("Finetuned Prediction")
    plt.axis("off")

    plt.savefig(f"{dataset_name}_finetuned", dpi=300, bbox_inches="tight")

class ImageMaskDataset(Dataset):
    def __init__(self, img_dir, mask_dir, images, masks, image_transforms=None, mask_transforms=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.images = images
        self.masks  = masks
        self.image_transforms = image_transforms
        self.mask_transforms = mask_transforms

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path  = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image_pil = Image.open(img_path).convert("RGB").resize((512,512), Image.BILINEAR)
        mask  = Image.open(mask_path).convert("L")
        mask = np.array(mask)
        mask = (mask > 128).astype(np.uint8)

        if self.image_transforms:
            image = self.image_transforms(image_pil)
        if self.mask_transforms:
            mask = self.mask_transforms(mask)

        return image, image_pil, mask

def get_bounding_box(ground_truth_map):
  if np.sum(ground_truth_map) == 0:
    return [0, 0, 0, 0]
  y_indices, x_indices = np.where(ground_truth_map > 0)
  x_min, x_max = np.min(x_indices), np.max(x_indices)
  y_min, y_max = np.min(y_indices), np.max(y_indices)
  H, W = ground_truth_map.shape
  x_min = max(0, x_min - np.random.randint(0, 20))
  x_max = min(W, x_max + np.random.randint(0, 20))
  y_min = max(0, y_min - np.random.randint(0, 20))
  y_max = min(H, y_max + np.random.randint(0, 20))
  bbox = [x_min, y_min, x_max, y_max]

  return bbox

class SAMDataset(Dataset):
  def __init__(self, dataset, processor):
    self.dataset = dataset
    self.processor = processor

  def __len__(self):
    return len(self.dataset)

  def __getitem__(self, idx):
    image, image_pil, mask = self.dataset[idx]
    ground_truth_mask = mask.squeeze(0).numpy()

    prompt = get_bounding_box(ground_truth_mask)

    inputs = self.processor(image_pil, input_boxes=[[prompt]], return_tensors="pt")

    inputs = {k:v.squeeze(0) for k,v in inputs.items()}

    inputs["ground_truth_mask"] = ground_truth_mask
    inputs["index"]=idx

    return inputs

torch.manual_seed(42)
torch.cuda.is_available()

device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)

# # Medical image dataset - Kvasir
dataset_name = "Kvasir"
img_dir = "Kvasir-SEG/images"
mask_dir = "Kvasir-SEG/masks"

# Camo dataset - CAMO-V.1.0
# dataset_name = "CAMO"
# img_dir = "CAMO-V.1.0/Images"
# mask_dir = "CAMO-V.1.0/GT"

all_images = sorted(os.listdir(img_dir))
all_masks  = sorted(os.listdir(mask_dir)) 

train_imgs, temp_imgs, train_masks, temp_masks = train_test_split( all_images, all_masks, test_size=0.2, random_state=42)
val_imgs, test_imgs, val_masks, test_masks = train_test_split(temp_imgs, temp_masks, test_size=0.5, random_state=42)

image_transforms = v2.Compose([
    v2.ToImage(),
    v2.Resize((256, 256), interpolation=T.InterpolationMode.BILINEAR),
    v2.ToDtype(torch.float32, scale=True)
])

mask_transforms = v2.Compose([
    v2.ToImage(),
    v2.Resize((256, 256), interpolation=T.InterpolationMode.NEAREST),
    v2.ToDtype(torch.long, scale=False)
])

train_dataset = ImageMaskDataset(
    img_dir=img_dir,
    mask_dir=mask_dir,
    images = train_imgs,
    masks = train_masks,
    image_transforms=image_transforms,
    mask_transforms=mask_transforms
)

val_dataset = ImageMaskDataset(
    img_dir=img_dir,
    mask_dir=mask_dir,
    images = val_imgs,
    masks = val_masks,
    image_transforms=image_transforms,
    mask_transforms=mask_transforms
)

test_dataset = ImageMaskDataset(
    img_dir=img_dir,
    mask_dir=mask_dir,
    images = test_imgs,
    masks = test_masks,
    image_transforms=image_transforms,
    mask_transforms=mask_transforms
)

processor = SamProcessor.from_pretrained("facebook/sam-vit-base")

SAM_train_dataset = SAMDataset(dataset=train_dataset, processor=processor)
SAM_val_dataset = SAMDataset(dataset=val_dataset, processor=processor)
SAM_test_dataset = SAMDataset(dataset=test_dataset, processor=processor)

idx = 99
sample = SAM_test_dataset[idx]
visualize(idx, sample, dataset_name)
