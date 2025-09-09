import torch
import torch.nn.functional as F
def contrastive_loss(A, B, label):
    """
    Args:
        A (torch.Tensor): Tensor A with shape (batch_size, 64, 128, 128)
        B (torch.Tensor): Tensor B with shape (batch_size, 128, 64, 64)
        label (torch.Tensor): Label tensor with shape (batch_size, 1, 512, 512)
                              where 1 represents change, and 0 represents no change.
    Returns:
        torch.Tensor: Contrastive loss.
    """
    shape1, shape2 = B.shape[-2], B.shape[-1]
    num_channels = A.shape[1]
    selected_channels = torch.randperm(num_channels)[:B.shape[-3]]  # 随机选取 64 个通道索引

    # Downsample A to match the spatial dimensions of B
    A_downsampled = F.interpolate(A[:, selected_channels, :, :], size=(shape1, shape2), mode='bilinear', align_corners=False)

    # Downsample the label to match the spatial dimensions of A_downsampled and B
    label_downsampled = F.interpolate(label.float(), size=(shape1, shape2), mode='nearest')

    # Flatten the spatial dimensions for contrastive learning
    A_flat = A_downsampled.view(A_downsampled.size(0), A_downsampled.size(1), -1)  # (batch_size, 64, 64*64)
    B_flat = B.view(B.size(0), B.size(1), -1)  # (batch_size, 128, 64*64)
    label_flat = label_downsampled.view(label_downsampled.size(0), -1)  # (batch_size, 64*64)

    # Calculate the L2 norm for each feature vector
    A_flat_norm = F.normalize(A_flat, dim=1)
    B_flat_norm = F.normalize(B_flat, dim=1)

    # Compute the similarity between A and B
    similarity = torch.bmm(A_flat_norm.permute(0, 2, 1), B_flat_norm)  # (batch_size, 64*64, 64*64)

    # Contrastive loss calculation
    positive_mask = (label_flat == 0).float().unsqueeze(2)  # (batch_size, 64*64, 1)
    negative_mask = (label_flat == 1).float().unsqueeze(2)  # (batch_size, 64*64, 1)

    # Define positive and negative losses
    positive_loss = (positive_mask * (1 - similarity)).sum()  # Maximize similarity
    negative_loss = (negative_mask * similarity).sum()  # Minimize similarity

    # Normalize loss by the number of positive and negative pairs
    positive_count = positive_mask.sum()
    negative_count = negative_mask.sum()

    loss = ((positive_loss / (positive_count + 1e-8)) + (negative_loss / (negative_count + 1e-8)))
    return loss