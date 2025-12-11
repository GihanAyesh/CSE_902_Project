import os
import monai
import torch
import cv2
import random
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.v2 as v2
from datasets import Dataset
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from transformers import SamProcessor, SamModel
from sklearn.model_selection import train_test_split
from torchvision.models.segmentation.deeplabv3 import DeepLabHead
from scipy import stats

def apply_gamma(img, gamma_range=(0.8, 1.2)):
    gamma = torch.empty(1).uniform_(*gamma_range).item()
    return img ** gamma

def get_edges_from_mask(gt_mask):
    edge_list = []
    for mask in gt_mask:
        m = mask.squeeze(0).cpu().numpy().astype(np.uint8) * 255
        edges = cv2.Canny(m, threshold1=50, threshold2=150)
        edges = (edges > 0).astype(np.float32)
        edge_list.append(edges)
    edges_tensor = torch.tensor(np.stack(edge_list), dtype=torch.float32).unsqueeze(1)
    return edges_tensor.to(gt_mask.device)

def mean_and_ci(values, confidence=0.95):
    values = np.array(values)
    n = len(values)
    if n < 2:
        return np.mean(values), np.nan, np.nan
    mean = np.mean(values)
    se = np.std(values, ddof=1) / np.sqrt(n)
    if n <= 30: 
        t_val = stats.t.ppf((1 + confidence) / 2, n - 1)
        ci_low = mean - t_val * se
        ci_high = mean + t_val * se
    else:
        ci_low = mean - 1.96 * se
        ci_high = mean + 1.96 * se
    return mean, ci_low, ci_high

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
        inputs = torch.sigmoid(inputs)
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
    def __init__(self, img_dir, mask_dir, images, masks, 
                 image_transforms=None, mask_transforms=None,
                 common_transforms=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.images = images
        self.masks = masks
        self.image_transforms = image_transforms
        self.mask_transforms = mask_transforms
        self.common_transforms = common_transforms
        
    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        mask = np.array(mask)
        mask = (mask > 128).astype(np.uint8)
        mask = Image.fromarray(mask)
        if self.common_transforms:
            seed = torch.randint(0, 1000000, (1,)).item()
            torch.manual_seed(seed)
            image = self.common_transforms(image)
            mask = self.common_transforms(mask)
        if self.image_transforms:
            image = self.image_transforms(image)

        if self.mask_transforms:
            mask = self.mask_transforms(mask)
        image_pil = Image.open(img_path).convert("RGB")
        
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

class SAMDeepLabDecoder(nn.Module):
    def __init__(self, embed_dim=256, out_channels=1, upsample_factor=16):
        super().__init__()
        self.decoder = DeepLabHead(in_channels=embed_dim, num_classes=out_channels)
        self.upsample_factor = upsample_factor
    
    def forward(
        self,
        image_embeddings,
        prompt_embeddings=None,
        input_points=None,
        input_boxes=None,
        input_masks=None,
        multimask_output=False,
        **kwargs
    ):
        x = image_embeddings
        mask_logits = self.decoder(x)

        if self.upsample_factor != 1:
            mask_logits = F.interpolate(
                mask_logits, scale_factor=self.upsample_factor, mode="bilinear", align_corners=False
            )
        low_res_masks = mask_logits
        iou_predictions = torch.zeros(low_res_masks.shape[0], 1, device=low_res_masks.device)

        return low_res_masks, iou_predictions
    
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)
    
class SAMUNetDecoder(nn.Module):
    def __init__(self, embed_dim=256, out_channels=1):
        super().__init__()
        self.up1 = nn.ConvTranspose2d(embed_dim, 128, kernel_size=2, stride=2)
        self.conv1 = ConvBlock(128, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv2 = ConvBlock(64, 64)
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(
        self,
        image_embeddings,
        prompt_embeddings=None,
        input_points=None,
        input_boxes=None,
        input_masks=None,
        multimask_output=False,
        **kwargs
    ):
        x = image_embeddings
        x = self.up1(x)
        x = self.conv1(x)
        x = self.up2(x)
        x = self.conv2(x)
        mask_logits = self.final(x)
        low_res_masks = mask_logits
        iou_predictions = torch.zeros(mask_logits.shape[0], 1, device=mask_logits.device)
        return low_res_masks, iou_predictions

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

# kvasir specific
# image_transforms = v2.Compose([
#     v2.ToImage(),
#     v2.RandomHorizontalFlip(p=0.5),
#     v2.RandomVerticalFlip(p=0.3),         
#     v2.RandomRotation(degrees=10), 
#     v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.05),  
#     v2.Lambda(lambda x: x ** torch.empty(1).uniform_(0.9, 1.1).item()),  
#     v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)), 
#     v2.Resize((256, 256)),
#     v2.ToDtype(torch.float32, scale=True),
# ])


train_common_transforms = v2.Compose([
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomRotation(degrees=5),
])

train_image_transforms = v2.Compose([
    v2.ToImage(),
    v2.ColorJitter(brightness=0.3, contrast=0.3),
    v2.RandomAdjustSharpness(sharpness_factor=1.5, p=0.3),
    v2.Resize((256, 256), interpolation=T.InterpolationMode.BILINEAR),
    v2.ToDtype(torch.float32, scale=True),
])

train_mask_transforms = v2.Compose([
    v2.ToImage(),
    v2.Resize((256, 256), interpolation=T.InterpolationMode.NEAREST),
    v2.ToDtype(torch.long, scale=False),
])

val_image_transforms = v2.Compose([
    v2.ToImage(),
    v2.Resize((256, 256), interpolation=T.InterpolationMode.BILINEAR),
    v2.ToDtype(torch.float32, scale=True),
])

val_mask_transforms = v2.Compose([
    v2.ToImage(),
    v2.Resize((256, 256), interpolation=T.InterpolationMode.NEAREST),
    v2.ToDtype(torch.long, scale=False),
])

# common_transforms = v2.Compose([
#     v2.RandomHorizontalFlip(p=0.5),
#     v2.RandomRotation(degrees=5),
#     v2.RandomPerspective(distortion_scale=0.1, p=0.3),
#     v2.ElasticTransform(alpha=20.0, sigma=5.0),
# ])

# image_transforms = v2.Compose([
#     v2.ToImage(),
#     v2.ColorJitter(brightness=0.3, contrast=0.3),
#     v2.Lambda(lambda x: apply_gamma(x, (0.8, 1.2))),
#     v2.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
#     v2.Resize((256, 256), interpolation=T.InterpolationMode.BILINEAR),
#     v2.ToDtype(torch.float32, scale=True),
# ])

# mask_transforms = v2.Compose([
#     v2.ToImage(),
#     v2.RandomPerspective(distortion_scale=0.1, p=0.3),
#     v2.ElasticTransform(alpha=20.0, sigma=5.0),
#     v2.Resize((256, 256), interpolation=T.InterpolationMode.NEAREST),
#     v2.ToDtype(torch.long, scale=False),
# ])

train_dataset = ImageMaskDataset(
    img_dir=img_dir,
    mask_dir=mask_dir,
    images = train_imgs,
    masks = train_masks,
    image_transforms=train_image_transforms,
    mask_transforms=train_mask_transforms,
    common_transforms=train_common_transforms
)

val_dataset = ImageMaskDataset(
    img_dir=img_dir,
    mask_dir=mask_dir,
    images = val_imgs,
    masks = val_masks,
    image_transforms=val_image_transforms,
    mask_transforms=val_mask_transforms
)

test_dataset = ImageMaskDataset(
    img_dir=img_dir,
    mask_dir=mask_dir,
    images = test_imgs,
    masks = test_masks,
    image_transforms=val_image_transforms,
    mask_transforms=val_mask_transforms
)

processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
model = SamModel.from_pretrained("facebook/sam-vit-base")

for name, param in model.named_parameters():
  if name.startswith("vision_encoder") or name.startswith("prompt_encoder"):
    param.requires_grad_(False)

model.to(device)

# model.mask_decoder = SAMDeepLabDecoder(embed_dim=256, out_channels=1)
# model.mask_decoder = SAMUNetDecoder(embed_dim=256, out_channels=1)
# model.mask_decoder.to(device)

seg_loss = DiceFocalLoss(weight_dice=0.7, weight_focal=0.3)

num_epochs = 20
learning_rate = 8e-4
batch_size = 8

model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3
)


SAM_train_dataset = SAMDataset(dataset=train_dataset, processor=processor)
SAM_train_dataloader = DataLoader(SAM_train_dataset, batch_size=batch_size, shuffle=True, drop_last = False)

SAM_val_dataset = SAMDataset(dataset=val_dataset, processor=processor)
SAM_val_dataloader = DataLoader(SAM_val_dataset, batch_size=batch_size, shuffle=False, drop_last = False)

SAM_test_dataset = SAMDataset(dataset=test_dataset, processor=processor)
SAM_test_dataloader = DataLoader(SAM_test_dataset, batch_size=batch_size, shuffle=False, drop_last = False)

for epoch in range(1, num_epochs+1):
    
    model.train()
    train_losses, train_dice, train_focal = [], [], []
    
    for batch in SAM_train_dataloader:
        optimizer.zero_grad()
        
        pixel_values = batch["pixel_values"].to(device)
        input_boxes = batch["input_boxes"].to(dtype=torch.float32, device=device)
        ground_truth_masks = batch["ground_truth_mask"].float().to(device)

        outputs = model(
            pixel_values=pixel_values,
            input_boxes=input_boxes,
            multimask_output=False
        )

        # predicted_masks = outputs.pred_masks
        # predicted_masks = F.interpolate(predicted_masks, size=(256, 256), mode='bilinear', align_corners=False)
        
        predicted_masks = outputs.pred_masks.squeeze(1)

        # Canny edge
        # gt = ground_truth_masks.unsqueeze(1)
        # edge_map = get_edges_from_mask(gt)
        # loss, loss_dice, loss_focal = seg_loss(predicted_masks, gt)
        # edge_weight = 1 + 2 * edge_map
        # loss = (loss * edge_weight).mean()

        loss, loss_dice, loss_focal = seg_loss(predicted_masks, ground_truth_masks.unsqueeze(1))
        
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
        train_dice.append(loss_dice.item())
        train_focal.append(loss_focal.item())
    
    train_loss_mean, train_loss_ci_low, train_loss_ci_high = mean_and_ci(train_losses)
    train_dice_mean, train_dice_ci_low, train_dice_ci_high = mean_and_ci(train_dice)
    train_focal_mean, train_focal_ci_low, train_focal_ci_high = mean_and_ci(train_focal)
    
    print(f"Epoch [{epoch}/{num_epochs}] TRAIN | "
          f"Loss: {train_loss_mean:.4f} [{train_loss_ci_low:.4f}, {train_loss_ci_high:.4f}] | "
          f"Dice: {train_dice_mean:.4f} [{train_dice_ci_low:.4f}, {train_dice_ci_high:.4f}] | "
          f"Focal: {train_focal_mean:.4f} [{train_focal_ci_low:.4f}, {train_focal_ci_high:.4f}]")
    
    model.eval()
    val_losses, val_dice, val_focal, val_ious = [], [], [], []
    
    with torch.no_grad():
        for batch in SAM_val_dataloader:
            pixel_values = batch["pixel_values"].to(device)
            input_boxes = batch["input_boxes"].to(dtype=torch.float32, device=device)
            ground_truth_masks = batch["ground_truth_mask"].float().to(device)
            
            outputs = model(
                pixel_values=pixel_values,
                input_boxes=input_boxes,
                multimask_output=False
            )

            # predicted_masks = outputs.pred_masks
            # predicted_masks = F.interpolate(predicted_masks, size=(256, 256), mode='bilinear', align_corners=False)
            
            predicted_masks = outputs.pred_masks.squeeze(1)
            loss, loss_dice, loss_focal = seg_loss(predicted_masks, ground_truth_masks.unsqueeze(1))
            
            pred_prob = torch.sigmoid(predicted_masks).cpu().numpy()
            pred_mask = (pred_prob > 0.5).astype(np.uint8)
            gt_mask = ground_truth_masks.cpu().numpy().squeeze()
            iou_score = calculate_iou(pred_mask, gt_mask)
            
            val_losses.append(loss.item())
            val_dice.append(loss_dice.item())
            val_focal.append(loss_focal.item())
            val_ious.append(iou_score)
    
    val_loss_mean, val_loss_ci_low, val_loss_ci_high = mean_and_ci(val_losses)
    val_dice_mean, val_dice_ci_low, val_dice_ci_high = mean_and_ci(val_dice)
    val_focal_mean, val_focal_ci_low, val_focal_ci_high = mean_and_ci(val_focal)
    val_iou_mean, val_iou_ci_low, val_iou_ci_high = mean_and_ci(val_ious)
    
    print(f"Epoch [{epoch}/{num_epochs}] VAL   | "
          f"Loss: {val_loss_mean:.4f} [{val_loss_ci_low:.4f}, {val_loss_ci_high:.4f}] | "
          f"Dice: {val_dice_mean:.4f} [{val_dice_ci_low:.4f}, {val_dice_ci_high:.4f}] | "
          f"Focal: {val_focal_mean:.4f} [{val_focal_ci_low:.4f}, {val_focal_ci_high:.4f}] | "
          f"IoU: {val_iou_mean:.4f} [{val_iou_ci_low:.4f}, {val_iou_ci_high:.4f}]")
 
model.eval()
test_losses, test_dice, test_focal, test_ious = [], [], [], []

with torch.no_grad():
    for batch in SAM_test_dataloader:
        pixel_values = batch["pixel_values"].to(device)
        input_boxes = batch["input_boxes"].to(dtype=torch.float32, device=device)
        ground_truth_masks = batch["ground_truth_mask"].float().to(device)
        
        outputs = model(
            pixel_values=pixel_values,
            input_boxes=input_boxes,
            multimask_output=False
        )

        # predicted_masks = outputs.pred_masks
        # predicted_masks = F.interpolate(predicted_masks, size=(256, 256), mode='bilinear', align_corners=False)
        
        predicted_masks = outputs.pred_masks.squeeze(1)
        loss, loss_dice, loss_focal = seg_loss(predicted_masks, ground_truth_masks.unsqueeze(1))
        
        pred_prob = torch.sigmoid(predicted_masks).cpu().numpy()
        pred_mask = (pred_prob > 0.5).astype(np.uint8)
        gt_mask = ground_truth_masks.cpu().numpy().squeeze()
        iou_score = calculate_iou(pred_mask, gt_mask)
        
        test_losses.append(loss.item())
        test_dice.append(loss_dice.item())
        test_focal.append(loss_focal.item())
        test_ious.append(iou_score)

test_loss_mean, test_loss_ci_low, test_loss_ci_high = mean_and_ci(test_losses)
test_dice_mean, test_dice_ci_low, test_dice_ci_high = mean_and_ci(test_dice)
test_focal_mean, test_focal_ci_low, test_focal_ci_high = mean_and_ci(test_focal)
test_iou_mean, test_iou_ci_low, test_iou_ci_high = mean_and_ci(test_ious)

print(f"TEST RESULTS | "
      f"Loss: {test_loss_mean:.4f} [{test_loss_ci_low:.4f}, {test_loss_ci_high:.4f}] | "
      f"Dice: {test_dice_mean:.4f} [{test_dice_ci_low:.4f}, {test_dice_ci_high:.4f}] | "
      f"Focal: {test_focal_mean:.4f} [{test_focal_ci_low:.4f}, {test_focal_ci_high:.4f}] | "
      f"IoU: {test_iou_mean:.4f} [{test_iou_ci_low:.4f}, {test_iou_ci_high:.4f}]")

# torch.save(model.state_dict(), f"sam_finetuned_canny_{dataset_name}.pth")
# torch.save(model.state_dict(), f"sam_finetuned_deephead_{dataset_name}.pth")
# torch.save(model.state_dict(), f"sam_finetuned_unet_{dataset_name}.pth")
torch.save(model.state_dict(), f"sam_finetuned_{dataset_name}.pth")


