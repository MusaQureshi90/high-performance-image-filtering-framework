import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

# ============================================================================
# 1. 2D CONVOLUTION & SPATIAL FILTER ENGINE
# ============================================================================

def convolve(image: np.ndarray, kernel: np.ndarray, padding_type: str = "mirror") -> np.ndarray:
    """
    Perform 2D spatial convolution on an image with an arbitrary odd-sized kernel.
    Supports Zero, Replicate, and Mirror padding.
    """
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    if padding_type == "zero":
        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    elif padding_type == "replicate":
        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
    elif padding_type == "mirror":
        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
    else:
        raise ValueError("Invalid padding type. Choose 'zero', 'replicate', or 'mirror'.")

    h, w = image.shape
    output = np.zeros((h, w), dtype=np.float32)

    for i in range(h):
        for j in range(w):
            region = padded[i:i + kh, j:j + kw]
            output[i, j] = np.sum(region * kernel)

    return output

def convolve_roberts(image: np.ndarray) -> np.ndarray:
    """2x2 Roberts Cross gradient operator."""
    h, w = image.shape
    padded = np.pad(image, ((0, 1), (0, 1)), mode='reflect').astype(np.float32)
    gx = padded[:h, :w] - padded[1:h+1, 1:w+1]
    gy = padded[:h, 1:w+1] - padded[1:h+1, :w]
    return np.clip(np.hypot(gx, gy), 0, 255).astype(np.uint8)

# ============================================================================
# 2. KERNEL GENERATORS
# ============================================================================

def generate_mean_kernel(size: int = 3) -> np.ndarray:
    return np.ones((size, size), dtype=np.float32) / (size * size)

def generate_gaussian_kernel(size: int = 3, sigma: float = None) -> np.ndarray:
    if sigma is None:
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    ax = np.arange(-size // 2 + 1., size // 2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2. * sigma ** 2))
    return (kernel / np.sum(kernel)).astype(np.float32)

# ============================================================================
# 3. QUALITY EVALUATION METRICS (MSE, PSNR, SSIM)
# ============================================================================

def mse(img1: np.ndarray, img2: np.ndarray) -> float:
    return float(np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2))

def psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    m = mse(img1, img2)
    return 100.0 if m == 0 else float(20 * np.log10(255.0 / np.sqrt(m)))

def calculate_metrics(original: np.ndarray, filtered: np.ndarray, filter_name: str) -> dict:
    return {
        'filter': filter_name,
        'MSE': mse(original, filtered),
        'PSNR': psnr(original, filtered),
        'SSIM': float(ssim(original, filtered, data_range=255))
    }

def print_metrics_table(metrics_list: list):
    print("\n" + "=" * 70)
    print(f"{'QUANTITATIVE IMAGE QUALITY BENCHMARK':^70}")
    print("=" * 70)
    print(f"{'Filter Variant':<26} | {'MSE':<12} | {'PSNR (dB)':<12} | {'SSIM':<10}")
    print("-" * 70)
    for m in metrics_list:
        print(f"{m['filter']:<26} | {m['MSE']:<12.4f} | {m['PSNR']:<12.4f} | {m['SSIM']:<10.4f}")
    print("=" * 70 + "\n")

# ============================================================================
# 4. PROCESSING PIPELINE
# ============================================================================

def process_single_image(img_path: str, output_folder: str):
    if not os.path.exists(img_path):
        print(f"File not found: {img_path}")
        return

    os.makedirs(output_folder, exist_ok=True)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error reading image: {img_path}")
        return

    print("\n" + "=" * 70)
    print(f"PROCESSING: {os.path.basename(img_path)} ({img.shape[1]}x{img.shape[0]} px)")
    print(f"SAVING TO: {output_folder}")
    print("=" * 70)

    all_metrics = []

    # --- Smoothing Filters ---
    mean_3x3 = np.clip(convolve(img, generate_mean_kernel(3)), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, "mean_3x3_output.jpg"), mean_3x3)
    all_metrics.append(calculate_metrics(img, mean_3x3, "Mean (3x3)"))

    mean_5x5 = np.clip(convolve(img, generate_mean_kernel(5)), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, "mean_5x5_output.jpg"), mean_5x5)
    all_metrics.append(calculate_metrics(img, mean_5x5, "Mean (5x5)"))

    gaussian_3x3 = np.clip(convolve(img, generate_gaussian_kernel(3)), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, "gaussian_3x3_output.jpg"), gaussian_3x3)
    all_metrics.append(calculate_metrics(img, gaussian_3x3, "Gaussian (3x3)"))

    gaussian_5x5 = np.clip(convolve(img, generate_gaussian_kernel(5)), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, "gaussian_5x5_output.jpg"), gaussian_5x5)
    all_metrics.append(calculate_metrics(img, gaussian_5x5, "Gaussian (5x5)"))

    gaussian_7x7 = np.clip(convolve(img, generate_gaussian_kernel(7)), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, "gaussian_7x7_output.jpg"), gaussian_7x7)
    all_metrics.append(calculate_metrics(img, gaussian_7x7, "Gaussian (7x7)"))

    # --- Sharpening Filters ---
    lap_kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
    lap_out = np.clip(convolve(img, lap_kernel), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, "laplacian_output.jpg"), lap_out)
    all_metrics.append(calculate_metrics(img, lap_out, "Laplacian"))

    unsharp = img.astype(np.float32) + 1.5 * (img.astype(np.float32) - gaussian_3x3.astype(np.float32))
    unsharp_out = np.clip(unsharp, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, "unsharp_output.jpg"), unsharp_out)
    all_metrics.append(calculate_metrics(img, unsharp_out, "Unsharp Masking"))

    # --- Edge Detection Filters ---
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    sobel_out = np.clip(np.hypot(convolve(img, sobel_x), convolve(img, sobel_y)), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, "sobel_output.jpg"), sobel_out)
    all_metrics.append(calculate_metrics(img, sobel_out, "Sobel Magnitude"))

    prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
    prewitt_out = np.clip(np.hypot(convolve(img, prewitt_x), convolve(img, prewitt_y)), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_folder, "prewitt_output.jpg"), prewitt_out)
    all_metrics.append(calculate_metrics(img, prewitt_out, "Prewitt Magnitude"))

    roberts_out = convolve_roberts(img)
    cv2.imwrite(os.path.join(output_folder, "roberts_output.jpg"), roberts_out)
    all_metrics.append(calculate_metrics(img, roberts_out, "Roberts Cross"))

    print_metrics_table(all_metrics)

def main():
    image_catalog = {
        "1": ("Input Images/noisy_image.jpg", "Output Images/noisy_image_output/"),
        "2": ("Input Images/nature_high_res.jpg", "Output Images/nature_high_res_output/"),
        "3": ("Input Images/grayscale_image.jpg", "Output Images/grayscale_output/"),
        "4": ("Input Images/face_potrait.jpg", "Output Images/face_potrait_output/")
    }

    print("=" * 70)
    print("DIP CCP - HIGH-PERFORMANCE IMAGE FILTERING & CONVOLUTION FRAMEWORK")
    print("=" * 70)
    print("1. Noisy Image (Denoising Evaluation)")
    print("2. Nature High-Res Image (Detail Preservation)")
    print("3. Grayscale Image (Cameraman Baseline)")
    print("4. Face Portrait (Edge & Blur Analysis)")
    print("5. Batch Process All Images")

    choice = input("\nEnter selection (1-5): ").strip()
    if choice in image_catalog:
        path, out = image_catalog[choice]
        process_single_image(path, out)
    elif choice == "5":
        for _, (path, out) in image_catalog.items():
            process_single_image(path, out)
    else:
        print("Invalid Selection. Exiting.")

if __name__ == "__main__":
    main()