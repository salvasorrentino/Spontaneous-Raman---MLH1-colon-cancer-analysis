import numpy as np
from scipy.ndimage import binary_dilation
from skimage.metrics import structural_similarity as ssim


def tolerant_f1(labels, pred, radius=2):
    scores = []

    for c in [1, 2]:  # Retained, Loss
        gt = labels == c
        pr = pred == c

        gt_dil = binary_dilation(gt, iterations=radius)
        pr_dil = binary_dilation(pr, iterations=radius)

        precision = (pr & gt_dil).sum() / (pr.sum() + 1e-8)
        recall = (gt & pr_dil).sum() / (gt.sum() + 1e-8)

        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        scores.append(f1)

    return np.mean(scores)


def block_composition_agreement(labels, pred, block_size=16):
    H, W = labels.shape
    scores = []

    for y in range(0, H, block_size):
        for x in range(0, W, block_size):

            gt_block = labels[y:y+block_size, x:x+block_size]
            pr_block = pred[y:y+block_size, x:x+block_size]

            gt_comp = np.bincount(gt_block.ravel(), minlength=3) / gt_block.size
            pr_comp = np.bincount(pr_block.ravel(), minlength=3) / pr_block.size

            # 1 = identical composition, 0 = completely different
            score = 1 - 0.5 * np.abs(gt_comp - pr_comp).sum()
            scores.append(score)

    return np.mean(scores)

def block_phenotype_agreement(labels, pred, block_size=4):
    H, W = labels.shape
    scores = []

    for y in range(0, H, block_size):
        for x in range(0, W, block_size):
            gt = labels[y:y+block_size, x:x+block_size]
            pr = pred[y:y+block_size, x:x+block_size]

            gt_cell = np.mean(gt > 0)
            pr_cell = np.mean(pr > 0)

            cell_score = 1 - abs(gt_cell - pr_cell)

            if (gt > 0).sum() == 0 or (pr > 0).sum() == 0:
                phen_score = 1 if (gt > 0).sum() == (pr > 0).sum() else 0
            else:
                gt_loss = np.mean(gt[gt > 0] == 2)
                pr_loss = np.mean(pr[pr > 0] == 2)
                phen_score = 1 - abs(gt_loss - pr_loss)

            scores.append((cell_score + phen_score) / 2)

    return np.mean(scores)


def phenotype_ssim(labels, pred):
    retained = ssim(
        (labels == 1).astype(float),
        (pred == 1).astype(float),
        data_range=1
    )

    loss = ssim(
        (labels == 2).astype(float),
        (pred == 2).astype(float),
        data_range=1
    )

    return (retained + loss) / 2