# 🖼️ High-Performance Image Filtering & 2D Convolution Framework

A modular spatial-domain Digital Image Processing (DIP) framework engineered in **Python** and **NumPy**. Implements arbitrary 2D convolution kernels, boundary condition handling (Zero, Replicate, and Mirror padding), and quantitative image quality evaluation (**MSE, PSNR, SSIM**).

---

## 🚀 Key Modules & Capabilities

* **Customizable 2D Convolution Engine:** Supports arbitrary odd-sized square masks ($3\times3, 5\times5, 7\times7$) with explicit boundary padding modes.
* **Spatial Filter Spectrum:**
  * **Smoothing:** Mean (Box) filter, Parametric Gaussian Blur with dynamic standard deviation $\sigma$.
  * **Sharpening:** 2nd-order Laplacian operator, Unsharp Masking with high-frequency boosting.
  * **Edge Detection:** Full gradient vector magnitudes for Sobel ($\sqrt{G_x^2 + G_y^2}$), Prewitt, and Roberts Cross.
* **Quantitative Quality Benchmarks:** Full numerical evaluation including Mean Squared Error (MSE), Peak Signal-to-Noise Ratio (PSNR), and Structural Similarity Index (SSIM).

---

## 🧮 Mathematical Formulations

### 2D Spatial Convolution
$$g(x, y) = \sum_{s=-a}^{a} \sum_{t=-b}^{b} w(s, t) \cdot f(x+s, y+t)$$

### Peak Signal-to-Noise Ratio (PSNR)
$$\text{MSE} = \frac{1}{M N} \sum_{i=0}^{M-1} \sum_{j=0}^{N-1} [I(i, j) - K(i, j)]^2$$
$$\text{PSNR} = 20 \cdot \log_{10}\left( \frac{\text{MAX}_I}{\sqrt{\text{MSE}}} \right)$$

---

## 📊 Benchmark Results

| Filter Variant | Kernel Size | MSE | PSNR (dB) | SSIM |
| :--- | :--- | :--- | :--- | :--- |
| **Mean Filter** | $3\times3$ | ~32.4 | ~33.02 dB | ~0.941 |
| **Gaussian Blur** | $5\times5$ | ~48.2 | ~31.30 dB | ~0.912 |
| **Laplacian** | $3\times3$ | ~215.1 | ~24.80 dB | ~0.650 |
| **Sobel Gradient** | $3\times3$ | ~410.8 | ~21.99 dB | ~0.584 |

---

## 🛠️ Built With

* **Language:** Python 3.10+
* **Libraries:** OpenCV (`cv2`), NumPy, Scikit-Image (`skimage.metrics`)

---

## 💻 Execution Guide

```bash
pip install -r requirements.txt
python main.py
```

---

## 👤 Author
**Muhammad Musa Qureshi**
* **GitHub:** [@MusaQureshi90](https://github.com/MusaQureshi90)
* **LinkedIn:** [Musa Qureshi](https://www.linkedin.com/in/musaqureshi90/)
