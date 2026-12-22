# Image Forensics Dataset Research

> **Status:** Phase 2 R&D Deliverable (Member 4)  
> **Project:** VERITAS (`PIXELTRACE` repository, commit `be481e1`)  
> **Policy:** Dataset counts and licenses below reflect verified published descriptions and official repositories. Do **not** assume commercial redistribution rights.

---

## 1. Summary Table

| Dataset | Primary Task | Modality / Scale (Published) | Ground-Truth Labels | License / Terms (Verified) | Official Source |
|---|---|---|---|---|---|
| **GenImage** (Zhu et al., NeurIPS 2023) | AI-generated image detection | Million-scale benchmark (real ImageNet-based + multi-generator synthetic images) | Image-level real vs. AI-generated + generator class | **CC BY-NC-SA 4.0** + non-commercial academic/research restriction | [GitHub: GenImage-Dataset/GenImage](https://github.com/GenImage-Dataset/GenImage) |
| **FaceForensics++** (Rössler et al., ICCV 2019) | Deepfake / face manipulation detection | 1,000 original YouTube videos manipulated via 4 methods (*Deepfakes, Face2Face, FaceSwap, NeuralTextures*) at RAW/HQ/LQ compression | Video/frame-level real vs. manipulated (+ masks in release) | Code: **MIT**; Data: custom **FaceForensics Terms of Use** (request form, academic/research, no redistribution) | [GitHub: ondyari/FaceForensics](https://github.com/ondyari/FaceForensics) |
| **Celeb-DF** (Li et al., CVPR 2020) | High-quality deepfake detection | 5,639 high-quality celebrity deepfake videos (+ real videos) | Video-level real vs. deepfake | Custom academic / **CC BY-NC** variants (strict non-commercial academic research; request form) | [GitHub: yuezunli/celeb-deepfakeforensics](https://github.com/yuezunli/celeb-deepfakeforensics) |
| **DFDC** (Dolhansky et al., 2020) | Deepfake detection in the wild | 100,000+ videos (paid consenting actors, varied lighting/compression) | Video-level real vs. fake | Meta **DFDC Dataset Terms / Research License Agreement** | [Meta AI DFDC](https://ai.meta.com/datasets/dfdc/) |
| **CASIA v2** | Image splicing & copy-move detection | 7,491 authentic + 5,123 tampered images | Image-level (+ community-curated binary masks on mirrors) | **Academic & research use only**; commercial use prohibited | Originally `forensics.idealtest.org` (CASIA) |
| **CoMoFoD** | Copy-move forgery detection & localization | 260 forged sets — Small (`512×512`) and Large (`3000×2000`) with transforms & post-processing | Originals, colored masks, binary ground-truth masks | Free for **academic/research use** under lab release terms; redistribution restricted | [FER Zagreb CoMoFoD](https://www.vcl.fer.hr/comofod/) |
| **COVERAGE** | Copy-move with similar genuine objects (SGOs) | 100 master/forged pairs | Duplication masks + tampering factor metrics | **Non-commercial research use only** | [GitHub: wenbihan/coverage](https://github.com/wenbihan/coverage) |
| **IMD2020** | Real-world image manipulation detection & localization | 35,000 real + 35,000 CG/inpainted + 2,010 real-life manipulated images with manual masks | Binary localization masks (splicing, copy-paste, retouching, inpainting) | **CC BY 4.0** (attribution required; permits academic & commercial use) | [UTIA CAS IMD2020](https://staff.utia.cas.cz/novozada/db/) |
| **Columbia Splicing (Block)** | Image splicing detection | 1,845 blocks (`128×128`), authentic vs. spliced | Block-level binary labels | **Research purposes only**; no redistribution; cite DVMM & source libraries | [Columbia DVMM Block Splicing](https://www.ee.columbia.edu/ln/dvmm/downloads/AuthSplicedDataSet/) |
| **Columbia Uncompressed Splicing** | Uncompressed image splicing | 183 authentic + 180 spliced natural scenes (retaining EXIF) | Image-level + masks (varies by release) | **Research purposes only**; no redistribution | [Columbia DVMM Uncompressed](https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/) |

---

## 2. Dataset Caveats & Forensic Risks

1. **License vs. Repository Mismatch:** Only **IMD2020** among the surveyed manipulation benchmarks uses **CC BY 4.0** (permissive with attribution). Every other dataset listed above restricts usage to academic/non-commercial research and/or prohibits redistribution. **Never commit raw dataset files to GitHub.**
2. **Compression & Format Shortcuts:** Early datasets (e.g., Columbia uncompressed vs. spliced JPEG mixtures, older CASIA v2 artifacts) allow detectors to memorize file format or JPEG quality differences instead of true tampering cues.
3. **Cross-Generator Overfitting:** An AI-generated detector trained on a narrow subset of GenImage generators may fail on newer diffusion or autoregressive generators released after 2023. Hold out unseen generator families during evaluation.
4. **Video-to-Image Domain Shift:** FaceForensics++, Celeb-DF, and DFDC are **video** datasets. Extracting still frames for VERITAS (image-only MVP) introduces codec compression artifacts and near-duplicate frame leakage if train/val/test splits are not grouped strictly by **source video/identity**.
5. **Small Benchmark Size for Localization:** COVERAGE (100 pairs), Columbia Uncompressed (363 images), and CoMoFoD (260 sets) are valuable **evaluation/stress-test** suites rather than primary training sets.
6. **Ethical & Privacy Considerations:** Deepfake datasets contain human likenesses (celebrities or YouTube subjects in Celeb-DF / FF++). Follow dataset access agreements and do not repurpose data for synthesis or re-identification.

---

## 3. Recommended Dataset Strategy for VERITAS (Hackathon MVP)

| Team Member | Recommended Use | Practical Caution |
|---|---|---|
| **Member 1 (AI Detector)** | Small stratified subset of **GenImage** for MVP prototyping + at least one **unseen generator holdout** for generalization testing (per PRD risk table). | Large full download causes delays; log exact subset IDs and generator names so results are reproducible. |
| **Member 2 (Manipulation Detector)** | Use pretrained weights where licensing permits (e.g., PSCC-Net / CAT-Net v2); evaluate on small held-out subsets of **IMD2020** (CC BY 4.0), **CoMoFoD**, and **COVERAGE** (stress test for genuine repeated textures). | Verify license before any commercial deployment; do not test on images already seen in training. |
| **Member 4 (QA / Testing)** | Maintain a small, documented, **locally stored** (git-ignored under `data/`) evaluation manifest containing genuine photos, AI-generated samples, manipulated samples, compressed variants, and synthetic malformed/edge-case test files. | Do not invent labels or aggregate metrics until real ground-truth manifest + real model predictions exist. |
