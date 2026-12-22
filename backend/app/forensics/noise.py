from pathlib import Path
import cv2
import numpy as np
from app.models.schemas import ForensicFinding, SeverityLevel


def analyze_noise(image_path: Path, analysis_id: str, outputs_dir: Path) -> ForensicFinding:
    """Analyze spatial high-frequency noise consistency across 4x4 image blocks."""
    out_dir = outputs_dir / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)
    noise_file = out_dir / "noise.png"
    rel_path = f"{analysis_id}/noise.png"

    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("OpenCV failed to decode image for noise analysis.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    residual = np.abs(gray.astype(np.float32) - denoised.astype(np.float32))

    # Save contrast-stretched noise residual visualization
    vis = np.clip(residual * 10.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(noise_file), vis)

    h, w = residual.shape
    block_stds: list[float] = []
    bh, bw = max(h // 4, 1), max(w // 4, 1)
    for r in range(4):
        for c in range(4):
            y0, y1 = r * bh, h if r == 3 else (r + 1) * bh
            x0, x1 = c * bw, w if c == 3 else (c + 1) * bw
            patch = residual[y0:y1, x0:x1]
            if patch.size > 0:
                block_stds.append(float(patch.std()))

    mean_block_std = float(np.mean(block_stds)) if block_stds else 0.0
    cv_blocks = float(np.std(block_stds) / max(mean_block_std, 1e-6)) if block_stds else 0.0
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if cv_blocks > 0.85:
        severity = SeverityLevel.medium
        interp = "High spatial variance in local noise residuals across image regions; may reflect splicing or heavy local smoothing."
    else:
        severity = SeverityLevel.info
        interp = "Local noise residual variance across image blocks falls within typical scene variation."

    return ForensicFinding(
        module="noise",
        indicator_name="Spatial Noise Residual Analysis",
        observed_result=f"mean_block_std={mean_block_std:.2f}, block_cv={cv_blocks:.2f}, laplacian_var={laplacian_var:.1f}",
        interpretation=interp,
        severity=severity,
        limitations=(
            "Natural scenes with mixed textures (e.g., smooth sky alongside foliage) exhibit legitimate regional noise "
            "and high-frequency differences; noise variance alone is not proof of manipulation."
        ),
        artifact_path=rel_path,
        details={
            "mean_block_std": round(mean_block_std, 4),
            "block_coefficient_of_variation": round(cv_blocks, 4),
            "laplacian_variance": round(laplacian_var, 2),
        },
    )
