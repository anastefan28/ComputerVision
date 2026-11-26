# HW4 – Medical image segmentation with U-Net: explained

## 1. What the homework asks

1. Build a **U-Net** segmentation model (using an existing implementation is allowed).
2. Download the **Brain Tumor** dataset (Google Drive link in the statement).
3. Split it **70% train / 30% test**, using as many images as your computer allows.
4. Train U-Net (with augmentation if needed), segment the test images, and report the **mean pixel accuracy**, **mean Jaccard (IoU)** and **mean Dice**.
5. **Modify** the architecture, "hoping to obtain better results", using one of the variants in the linked review paper (Siddique et al., *U-Net and its variants for medical image segmentation*).
6. Test U-Net on the **Pratheepan** skin dataset from Lab 2.

## 2. What we did

| Step | In the notebook |
|---|---|
| Framework | PyTorch on the Mac GPU (`mps`) |
| Data | All 3064 MRI slices (512×512, grayscale) with 0/255 masks, resized to **128×128**. Split: 2144 train / 920 test. |
| Model | `UNet`: 5 levels, filters 32 → 64 → 128 → 256 → 512 |
| Training | 30 epochs, Adam (lr 0.001), batch size 16, loss = BCE + Dice, random horizontal flip |
| Variant | `AttentionUNet` (Section 2.3 of the review paper) |
| Pratheepan | All 78 images (32 face + 46 family), RGB, 54 train / 24 test, 100 epochs, batch size 8 |

## 3. Theory

### Semantic segmentation
Classification gives one label per **image**. Segmentation gives one label per **pixel**, so the output is a mask with the same size as the input. Here there are 2 classes (tumor / background), so the network outputs one number per pixel.

### U-Net (Ronneberger et al., 2015)
- **Encoder (left of the "U").** Each level applies two 3×3 conv + ReLU, then a 2×2 max pool. The size is halved and the number of filters doubled. The network learns *what* is in the image but loses *where* exactly.
- **Bottleneck.** The smallest, most abstract representation (8×8×512 for a 128×128 input).
- **Decoder (right of the "U").** A 2×2 **up-convolution** (`ConvTranspose2d`, a learned upsampling) doubles the size and halves the filters, followed by two 3×3 convs.
- **Skip connections.** The encoder features of the same level are **concatenated** with the upsampled decoder features. They bring back the fine spatial detail lost by pooling, which is why U-Net produces sharp boundaries.
- **Final 1×1 conv.** Maps the 32 channels to 1 value per pixel (a logit). Sigmoid(logit) > 0.5, which is the same as logit > 0, means tumor.

**Our differences from the original paper (Figure 1 of the statement):**
- *Padding.* The original uses "valid" convs, so 572 → 388 and the skip connections must be **cropped** ("copy and crop" in the figure). We use padding = 1, so sizes stay equal and no cropping is needed.
- *Batch normalization* after each conv. It normalizes activations, which allows a higher learning rate and faster, more stable training. It wasn't in the 2015 paper, but nearly all modern implementations use it.

### Loss: BCE + Dice
- **Binary cross entropy** scores each pixel independently. Background is about 98% of the pixels (see below), so BCE alone pushes the model to predict "background everywhere".
- **Dice loss** = 1 − soft Dice. It measures the overlap between the prediction and the tumor, so the background doesn't dominate it. The `+1` in the formula avoids division by zero.
- Their sum gives stable per-pixel gradients (BCE) and focus on the small object (Dice).

### Augmentation
The original paper used elastic deformations. We only flip horizontally (brains are roughly left-right symmetric), which is simple and doubles the variety for free. With 2144 images, heavy augmentation isn't critical.

### The metrics
For one image, with TP, TN, FP and FN counted over the pixels:

- Pixel accuracy = (TP + TN) / (TP + TN + FP + FN)
- IoU (Jaccard) = TP / (TP + FN + FP), where intersection = TP and union = TP + FN + FP
- Dice = 2TP / (2TP + FN + FP)

"Mean" means each metric is computed **per image**, then averaged over the test images.

**Why pixel accuracy is misleading here.** The tumor covers only **1.7%** of the image on average (computed over all 3064 masks at 128×128; the range is 0.1% to 9.7%). A model that predicts **no tumor at all** would get about **98.3%** pixel accuracy. IoU and Dice ignore TN, the huge background, so they show the real quality.

**Dice vs IoU.** For a single image, Dice = 2·IoU / (1 + IoU), so Dice is always ≥ IoU and they rank models the same way. That's why the Dice column is always higher.

### Attention U-Net (Oktay et al., 2018; review paper Section 2.3)
An **attention gate** on each skip connection learns a weight between 0 and 1 for every pixel of the encoder features, before they are concatenated:

```
a = sigmoid( psi( ReLU( Wx·skip + Wg·g ) ) )      output = skip · a
```

- `skip` holds the encoder features: fine detail, but they include everything (skull, healthy tissue).
- `g`, the gating signal, holds the decoder features: coarse, but they "know" where the tumor is.
- Wx, Wg and psi are 1×1 convs. Where a ≈ 0 the encoder features are suppressed, and where a ≈ 1 they pass.

**Our simplification:** in the paper, `g` comes from the coarser level (half resolution) and is resampled. We take `g` *after* the up-convolution, so it already has the same size as `skip` and the "grid resampler" from the paper's Figure 3 isn't needed.

In code, the only difference between the two models is the `skip()` method: `UNet` returns the skip features unchanged, and `AttentionUNet` passes them through the gate.

## 4. Results explained

| Model | Pixel accuracy | IoU | Dice |
|---|---|---|---|
| U-Net (brain) | 0.9926 | 0.6357 | 0.7260 |
| Attention U-Net (brain) | 0.9925 | 0.6288 | 0.7199 |
| U-Net (Pratheepan) | 0.9253 | 0.6917 | 0.8005 |

### Why Attention U-Net didn't improve
*(The numbers are verified from the notebook output; the reasons are inference.)*
- The gap is 0.6 Dice points from a **single** training run. Retraining the same model with another random seed typically moves the result by 1–2 points, so the two models are effectively **equal**.
- The attention model ended training with a *lower* loss (0.2039 vs 0.2095) but a lower test score, a hint of slight overfitting.
- The gate is simplified: `g` has the same resolution as `skip`, so it has less global context than the paper's version.
- Attention helps most when the object is small in a large, cluttered image. At 128×128, and with tumors usually brighter than the surrounding tissue, plain U-Net already localizes them well.
- How to check: train both models with 3 seeds and compare mean ± std.

### Pratheepan: lower accuracy but higher Dice than brain
- **Lower pixel accuracy (0.925):** skin covers **18.5%** of the image on average (vs 1.7% tumor), so accuracy isn't inflated by a huge background. It is a more honest number.
- **Higher Dice (0.80):** bigger objects are easier to overlap. Missing a 3-pixel border costs much more on a tiny tumor than on a large face.
- **Better than Lab 2** (pixel accuracy 0.78–0.84 for the RGB/HSV/YCbCr/Kolkur thresholds). A threshold only looks at a pixel's **color**. U-Net also uses **context and shape**: a skin-colored wall or piece of wood isn't a face, and a shadowed cheek still is. *(Inference.)*
- The numbers aren't exactly comparable: Lab 2 was evaluated on all 78 images with pooled pixel counts, here on the 24 test images with a per-image mean.
- Only 54 training images, so 100 epochs were needed. The loss is noisier (it goes up and down) because each epoch is only 7 batches.

## 5. Limitations (good to mention if asked)
- One run per model, fixed seed, no validation set (fixed epoch count, no early stopping).
- 128×128 resolution: small tumors lose detail. 256×256 would be more precise but about 4–5× slower per epoch.
- Augmentation is only horizontal flips.

## 6. Things the professor might ask
- *Why skip connections?* Pooling loses spatial detail; the skip connections bring it back to the decoder, which gives sharp boundaries.
- *Up-convolution vs deconvolution?* An up-convolution (transposed conv) is a *learned upsampling*. It is not the mathematical inverse of a convolution (deconvolution).
- *Why did you not need cropping?* We use padded convs, so the encoder and decoder feature maps have the same size.
- *Why is pixel accuracy 99%?* Because 98% of the pixels are background: an all-black mask would already score 98.3%.
- *Why Dice loss?* The class imbalance; it optimizes the overlap with the tumor directly.
- *What does the attention gate do?* It weights the encoder features pixel by pixel, guided by the decoder, to suppress irrelevant regions.
- *Why Dice ≥ IoU?* Dice = 2·IoU/(1 + IoU) ≥ IoU for any IoU in [0, 1].
