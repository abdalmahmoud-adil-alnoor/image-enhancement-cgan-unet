# Image Enhancement with a Conditional GAN and U-Net Design

A working image enhancement project that restores degraded images: dark, blurry, noisy captures with a cool color cast go in, and brighter, cleaner, sharper images come out. The project is built around the conditional GAN idea, where a U-Net generator receives the degraded image as its condition and learns to produce the clean version, while a PatchGAN discriminator judges pairs of degraded and candidate images patch by patch.

## Honest scope of this demo

Please read this section before quoting any number from this repository.

- The data is synthetic. Clean images are procedurally drawn outdoor scenes with sky, sun, mountains, buildings, trees and a road, generated in code at 64 by 64 pixels. No photographs are used and no result here describes performance on real photos.
- The measured results come from a lightweight learned model written in NumPy, not from a trained neural network. TensorFlow and PyTorch were not available in the environment where this demo was built, so claiming CGAN training results would have been dishonest.
- The full conditional GAN architecture is included as real PyTorch code in `src/architecture.py`: a U-Net generator with skip connections, a conditional PatchGAN discriminator, and one complete adversarial training step with the standard binary cross entropy plus L1 reconstruction loss. That code is defined and ready for retraining where PyTorch is installed, but it was not trained for the numbers below.
- The NumPy model is trained on exactly the same kind of paired data a CGAN consumes. Each degraded image is the condition and its clean partner is the target, so the pipeline, the evaluation and the figures carry over directly when the generator is swapped in.

## Results

Held out test set of 40 synthetic scenes that the model never saw during training. Training used 140 synthetic scenes. Higher PSNR and SSIM are better, lower MAE is better.

| Method | PSNR (dB) | SSIM | MAE |
| --- | ---: | ---: | ---: |
| Degraded input | 13.56 | 0.414 | 0.174 |
| Classical baseline | 16.53 | 0.467 | 0.124 |
| Learned patch model | 23.12 | 0.630 | 0.045 |

The learned model improves PSNR by 9.56 dB over the degraded input and by 6.59 dB over the classical baseline. SSIM rises from 0.414 to 0.630, and mean absolute error falls by about 74 percent, from 0.174 to 0.045. The exact figures are stored in `results.json` and are reproduced by running the main script.

![Before and after grid](before-after-grid.png)

## How the degradation works

Each clean scene is degraded in a fixed sequence that imitates a poor capture:

1. Two passes of 3 by 3 box blur, which soften edges and fine detail.
2. Low light through a gamma curve that darkens midtones and shadows.
3. A cool color cast that weakens red and strengthens blue.
4. Contrast compression toward mid gray, which washes the image out.
5. Gaussian sensor noise.

Because every degraded image keeps its clean partner, the restoration task is fully supervised and measurable with PSNR, SSIM and MAE.

## How the learned model works

The runnable model learns a direct mapping from degraded patches to clean pixels:

- For every pixel, the feature vector holds the flattened RGB values of the 7 by 7 patch around it, plus the square root and square of the center pixel, which help invert the gamma darkening, plus a constant bias term. That gives 154 features per pixel.
- Ridge regression is fitted in closed form by accumulating the normal equations over all pixels of all training images, so training is exact, fast and deterministic. There is no random initialization and no epoch tuning.
- The patch context is what makes one linear model effective here. It can brighten, remove the color cast, average out noise and partly undo blur in a single step, because neighboring pixels carry the information needed for each of those corrections.
- Prediction applies the same patch features to a new image and clips the output to the valid range. Trained weights are saved to the models folder and can be reloaded for single image enhancement.

The classical baseline needs no training. It applies a light denoise, gray world white balance, gamma correction, percentile contrast stretch and mild unsharp masking. It helps, but it cannot use learned spatial context, which is why the learned model beats it by a wide margin.

## The conditional GAN design

The deep learning design in `src/architecture.py` follows the pix2pix pattern:

- Generator: a U-Net encoder decoder with eight downsampling blocks, seven upsampling blocks and skip connections that concatenate encoder feature maps into the matching decoder stages. Skip connections preserve edges and fine detail that a plain encoder decoder tends to lose. The degraded image is the generator input, which is what makes the GAN conditional.
- Discriminator: a PatchGAN that receives the degraded image concatenated with either the clean target or the generated image, and outputs a grid of real or fake scores, one per image patch. Judging patches instead of the whole image pushes the generator toward sharp local texture.
- Losses: binary cross entropy with logits for the adversarial term, plus an L1 reconstruction loss between generated and clean images with weight 100, which anchors colors and overall structure.
- Optimizer: Adam with learning rate 0.0002 and betas of 0.5 and 0.999, the standard pix2pix setting.

To retrain the network, install PyTorch, build paired tensors scaled to the range from minus one to one, create the pair with the builder function in the architecture module, and call the provided training step inside your epoch loop. The synthetic pairs from the data module work for a first run, and a real paired dataset such as low light and normal light photo pairs is the natural next step. For 64 by 64 images, trim the encoder and decoder block counts so the spatial size stays valid through the bottleneck.

## Project layout

```text
image-enhancement-cgan-unet/
  main.py            train, evaluate, write figures and results
  demo.py            quick small run of the full pipeline
  predict.py         enhance one image file with the trained model
  requirements.txt   Python dependencies for the NumPy demo
  results.json       exact metrics from the recorded run
  src/
    data.py          synthetic scenes and the degradation pipeline
    model.py         learned patch model and classical baseline
    metrics.py       PSNR, SSIM and MAE in plain NumPy
    architecture.py  PyTorch CGAN and U-Net definition for retraining
    visualize.py     figures saved into the assets folder
  tests/             pytest suite for data, metrics and models
  assets/            result figures used in this README
  models/            trained patch model weights
```

## How to run

Install the dependencies, then run the main script. It builds the synthetic data, trains the model, evaluates on held out scenes and regenerates every figure.

```bash
pip install -r requirements.txt
python main.py
```

Useful variations:

```bash
python demo.py
python main.py --train-count 60 --test-count 20
python main.py --patch-size 9
python predict.py input.png output.png
```

The prediction script loads the trained weights from the models folder. On a fresh checkout without weights, it first trains a small model on synthetic scenes so it still works. Because training data is synthetic, treat enhancement of real photographs as a demonstration of the pipeline rather than a production quality result.

## Tests

```bash
python -m pytest tests/ -q
```

The suite covers scene generation and determinism, the degradation effect, metric correctness on identical and noisy images, patch feature shapes, end to end improvement of the learned model over the degraded input, prediction shape and range, weight saving and loading, the classical baseline, and the architecture specification.

## Limitations and next steps

- Synthetic flat color scenes are easier than real photographs. Texture, skin tones, mixed lighting and real sensor noise will all be harder, and the linear patch model will plateau quickly there.
- The patch model restores brightness, color and noise well but cannot invent detail that blur removed. A trained U-Net generator should recover sharper edges, and the adversarial loss should add realistic texture.
- Natural extensions are training the included CGAN on a real paired dataset, comparing patch sizes and ridge strengths, adding a validation split for early stopping of the network, and reporting per image metric distributions instead of means only.

## Author

Abdalmahmoud Adil Alnoor Suliman. Data analyst and data scientist based in Riyadh, Saudi Arabia.

## License

MIT. See the LICENSE file for details.

## Portfolio

Project page: [Image Quality Enhancement CGAN U Net by Abdalmahmoud Adil Alnoor Suliman](https://abdalmahmoud-adil.pages.dev/en/projects/image-enhancement-cgan-unet/) · [Arabic project page](https://abdalmahmoud-adil.pages.dev/ar/projects/image-enhancement-cgan-unet/) · [Portfolio](https://abdalmahmoud-adil.pages.dev/en/)
