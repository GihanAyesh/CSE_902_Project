import os
import monai
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.v2 as v2
import matplotlib.pyplot as plt
from datasets import Dataset
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from transformers import SamProcessor, SamModel
from sklearn.model_selection import train_test_split

def calculate_iou(predictions, labels):
    sum_iou = 0
    for pred, label in zip(predictions, labels):
        y_true = np.array(label, dtype=bool).squeeze()
        y_pred = np.array(pred, dtype=bool).squeeze()

        intersection = np.logical_and(y_true, y_pred)
        union = np.logical_or(y_true, y_pred)

        iou = np.sum(intersection) / np.sum(union) if np.sum(union) > 0 else 1.0
        sum_iou += iou

    mean_iou = sum_iou / len(predictions)
    return mean_iou

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)  # binary case
        targets = targets.float()
        BCE = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.where(targets == 1, inputs, 1 - inputs)
        loss = self.alpha * (1 - pt) ** self.gamma * BCE
        return loss.mean()

class DiceFocalLoss(nn.Module):
    def __init__(self, weight_dice=0.5, weight_focal=0.5):
        super().__init__()
        self.dice = monai.losses.DiceLoss(sigmoid=True, reduction='mean')
        self.focal = FocalLoss(alpha=0.75, gamma=2.0)

        self.weight_dice = weight_dice
        self.weight_focal = weight_focal

    def forward(self, outputs, targets):
        loss_dice = self.dice(outputs, targets)
        loss_focal = self.focal(outputs, targets)

        total_loss = self.weight_dice * loss_dice + self.weight_focal * loss_focal
        return total_loss, loss_dice, loss_focal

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
  
def visualization (sample, dataset_name, mods="no_mods"):
    pixel_values = sample["pixel_values"].unsqueeze(0).to(device)
    input_boxes = sample["input_boxes"].unsqueeze(0).to(dtype=torch.float32, device=device)
    gt_mask = sample["ground_truth_mask"].squeeze()
    with torch.no_grad():
        outputs = model(
            pixel_values=pixel_values,
            input_boxes=input_boxes,
            multimask_output=False
        )

    pred_mask_logits = outputs.pred_masks.squeeze(1) 
    pred_mask_prob = torch.sigmoid(pred_mask_logits).cpu().numpy()
    pred_mask = (pred_mask_prob > 0.5).astype(np.uint8).squeeze()
    img = sample["pixel_values"].permute(1, 2, 0).cpu().numpy()
    img = (img - img.min()) / (img.max() - img.min())

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(img)
    plt.title(f"{dataset_name}-{idx}")
    plt.axis("off")
    plt.subplot(1, 3, 2)
    plt.imshow(gt_mask, cmap="gray")
    plt.title("Ground Truth Mask")
    plt.axis("off")
    plt.subplot(1, 3, 3)
    plt.imshow(pred_mask, cmap="jet", alpha=0.8)
    plt.title("Predicted Mask")
    plt.axis("off")

    plt.savefig(f"{dataset_name}_{mods}", dpi=300, bbox_inches="tight")

torch.manual_seed(42)
torch.cuda.is_available()

device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)

# uncomment from 182 to 231
# # # Medical image dataset - Kvasir
# # dataset_name = "Kvasir"
# # img_dir = "Kvasir-SEG/images"
# # mask_dir = "Kvasir-SEG/masks"

# # # Camo dataset - CAMO-V.1.0
# # dataset_name = "CAMO"
# # img_dir = "CAMO-V.1.0/Images"
# # mask_dir = "CAMO-V.1.0/GT"

# all_images = sorted(os.listdir(img_dir))
# all_masks  = sorted(os.listdir(mask_dir)) 


# # for fname in os.listdir(img_dir):
# #     if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
# #         file_path = os.path.join(img_dir, fname)
# #         print("Deleting:", file_path)
# #         os.remove(file_path)

# # Split together to maintain correspondence
# train_imgs, temp_imgs, train_masks, temp_masks = train_test_split( all_images, all_masks, test_size=0.2, random_state=42)
# val_imgs, test_imgs, val_masks, test_masks = train_test_split(temp_imgs, temp_masks, test_size=0.5, random_state=42)

# train_dataset = ImageMaskDataset(
#     img_dir=img_dir,
#     mask_dir=mask_dir,
#     images = train_imgs,
#     masks = train_masks,
#     image_transforms=image_transforms,
#     mask_transforms=mask_transforms
# )

# val_dataset = ImageMaskDataset(
#     img_dir=img_dir,
#     mask_dir=mask_dir,
#     images = val_imgs,
#     masks = val_masks,
#     image_transforms=image_transforms,
#     mask_transforms=mask_transforms
# )

# test_dataset = ImageMaskDataset(
#     img_dir=img_dir,
#     mask_dir=mask_dir,
#     images = test_imgs,
#     masks = test_masks,
#     image_transforms=image_transforms,
#     mask_transforms=mask_transforms
# )

# uncomment from 234 to 275
# #Camo Dataset - COD10K
# dataset_name = "COD10K"
# train_img_dir = 'COD10K-v3/Train/Image' 
# train_mask_dir = 'COD10K-v3/Train/GT_Object' 
# test_img_dir = 'COD10K-v3/Test/Image' 
# test_mask_dir = 'COD10K-v3/Test/GT_Object' 

# Shadow dataset - ISTD
dataset_name = "ISTD"
train_img_dir = "ISTD_Dataset/train/train_A"
train_mask_dir = "ISTD_Dataset/train/train_B"
test_img_dir = "ISTD_Dataset/test/test_A"
test_mask_dir = "ISTD_Dataset/test/test_B"

train_images = sorted(os.listdir(train_img_dir))
train_masks  = sorted(os.listdir(train_mask_dir)) 
test_images = sorted(os.listdir(test_img_dir))
test_masks  = sorted(os.listdir(test_mask_dir)) 

train_images, val_images, train_masks, val_masks = train_test_split( train_images, train_masks, test_size=0.2, random_state=42)


# image_transforms = v2.Compose([
#     v2.ToImage(),
#     v2.Resize((256, 256)),
#     v2.ToDtype(torch.float32, scale=True)
# ])

# mask_transforms = v2.Compose([
#     v2.ToImage(),
#     v2.Resize((256, 256), interpolation=T.InterpolationMode.NEAREST),
#     v2.ToDtype(torch.long, scale=False)
# ])

image_transforms = v2.Compose([
    v2.ToImage(),

    # --- Augmentations ---
    v2.RandomHorizontalFlip(p=0.5),
    v2.ColorJitter(brightness=0.3, contrast=0.3),
    v2.RandomAdjustSharpness(sharpness_factor=1.5, p=0.3),
    v2.RandomRotation(degrees=5),

    v2.Resize((256, 256), interpolation=T.InterpolationMode.BILINEAR),
    v2.ToDtype(torch.float32, scale=True),
])

mask_transforms = v2.Compose([
    v2.ToImage(),
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomRotation(degrees=5, interpolation=T.InterpolationMode.NEAREST),
    v2.Resize((256, 256), interpolation=T.InterpolationMode.NEAREST),
    v2.ToDtype(torch.long, scale=False),
])


train_dataset = ImageMaskDataset(
    img_dir=train_img_dir,
    mask_dir=train_mask_dir,
    images = train_images,
    masks = train_masks,
    image_transforms=image_transforms,
    mask_transforms=mask_transforms
)

val_dataset = ImageMaskDataset(
    img_dir=train_img_dir,
    mask_dir=train_mask_dir,
    images = val_images,
    masks = val_masks,
    image_transforms=image_transforms,
    mask_transforms=mask_transforms
)

test_dataset = ImageMaskDataset(
    img_dir=test_img_dir,
    mask_dir=test_mask_dir,
    images = test_images,
    masks = test_masks,
    image_transforms=image_transforms,
    mask_transforms=mask_transforms
)

processor = SamProcessor.from_pretrained("facebook/sam-vit-base")

SAM_train_dataset = SAMDataset(dataset=train_dataset, processor=processor)
SAM_train_dataloader = DataLoader(SAM_train_dataset, batch_size=8, shuffle=True, drop_last = False)

SAM_val_dataset = SAMDataset(dataset=val_dataset, processor=processor)
SAM_val_dataloader = DataLoader(SAM_val_dataset, batch_size=8, shuffle=True, drop_last = False)

SAM_test_dataset = SAMDataset(dataset=test_dataset, processor=processor)
SAM_test_dataloader = DataLoader(SAM_test_dataset, batch_size=8, shuffle=True, drop_last = False)

model = SamModel.from_pretrained("facebook/sam-vit-base")

for name, param in model.named_parameters():
  if name.startswith("vision_encoder") or name.startswith("prompt_encoder"):
    param.requires_grad_(False)

model.to(device)

# Note: Hyperparameter tuning could improve performance here
optimizer = Adam(model.mask_decoder.parameters(), lr=1e-5, weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3
)

seg_loss = DiceFocalLoss(weight_dice=0.7, weight_focal=0.3)

model.eval()

total_loss = 0
total_dice = 0
total_focal = 0
total_iou = 0
count = 0

with torch.no_grad():
    for batch in SAM_test_dataloader:
      input_boxes_to_float32 = batch["input_boxes"].to(dtype=torch.float32, device=device)
      outputs = model(pixel_values=batch["pixel_values"].to(device),
                input_boxes=input_boxes_to_float32,
                multimask_output=False)
      predicted_masks = outputs.pred_masks.squeeze(1)
      ground_truth_masks = batch["ground_truth_mask"].float().to(device)
      loss, loss_dice, loss_focal = seg_loss(predicted_masks, ground_truth_masks.unsqueeze(1))

      medsam_seg_prob = torch.sigmoid(predicted_masks).detach().cpu().numpy().squeeze()
      predicted_masks = (medsam_seg_prob > 0.5).astype(np.uint8)
      iou_score = calculate_iou(predicted_masks, ground_truth_masks.detach().cpu().numpy().squeeze())

      total_loss += loss.item()
      total_dice += loss_dice.item()
      total_focal += loss_focal.item()
      total_iou += iou_score
      count+=1

      if count % 10 == 0:
        print(f"count:{count} loss:{loss.item():<10.4f} dice:{loss_dice.item():<10.4f} focal:{loss_focal.item():<10.4f} iou:{iou_score:<10.4f}")

avg_loss = total_loss / len(SAM_test_dataloader)
avg_loss_dice = total_dice / len(SAM_test_dataloader)
avg_loss_focal = total_focal / len(SAM_test_dataloader)
mean_iou = total_iou / len(SAM_test_dataloader)

print("Test Loss:", avg_loss)
print("Test Loss Dice:", avg_loss_dice)
print("Test Loss Focal :", avg_loss_focal)
print("Test IoU :", mean_iou)

# idx = 90
# sample = SAM_test_dataset[idx]
# visualization(sample, dataset_name)


