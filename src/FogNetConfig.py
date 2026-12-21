"""
FogNet building blocks (Kamangir et al., 2021, "FogNet: A multiscale 3D CNN with
double-branch dense block and attention mechanism for fog prediction",
Machine Learning with Applications 5, 100038).

Tensors use the Conv3d layout (N, C, D, H, W): C = feature maps, D = variable axis,
H x W = the 32 x 32 grid. A 1 x 1 x k (W x H x D) kernel in the paper is
kernel_size=(k, 1, 1) here. Details the paper does not specify are marked
"Unspecified in paper".
"""
import torch
import torch.nn as nn

GROWTH_RATE = 12     # filters per dense layer (Section 2.4.5)
DENSE_LAYERS = 4     # layers per dense block (Fig. 3, Section 2.4.5)


class DenseLayer(nn.Module):
    """BN -> PReLU -> 3D convolution (Fig. 3)."""
    def __init__(self, in_channels, kernel_size, padding):
        super().__init__()
        self.bn = nn.BatchNorm3d(in_channels)
        self.prelu = nn.PReLU()
        self.conv = nn.Conv3d(in_channels, GROWTH_RATE, kernel_size=kernel_size, padding=padding)

    def forward(self, x):
        return self.conv(self.prelu(self.bn(x)))


class DenseBlock(nn.Module):
    """
    Four densely connected layers (Eq. 5): each layer sees the block input and the
    outputs of all previous layers. Returns the concatenated outputs of the 4 layers,
    4 x 12 = 48 feature maps (Sec. 2.4.5, Fig. 6).
    """
    def __init__(self, in_channels, kernel_size, padding):
        super().__init__()
        self.layers = nn.ModuleList([
            DenseLayer(in_channels + i * GROWTH_RATE, kernel_size, padding)
            for i in range(DENSE_LAYERS)
        ])

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            features.append(layer(torch.cat(features, dim=1)))
        return torch.cat(features[1:], dim=1)


class VariableDenseBlock(DenseBlock):
    """Variable-wise dense block: kernel 1 x 1 x 9 along the variable axis."""
    def __init__(self, in_channels):
        super().__init__(in_channels, kernel_size=(9, 1, 1), padding=(4, 0, 0))


class SpatialDenseBlock(DenseBlock):
    """Spatial-wise dense block: kernel 3 x 3 x 1 over the horizontal grid."""
    def __init__(self, in_channels):
        super().__init__(in_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))


class DimensionReduction(nn.Module):
    """
    1 x 1 x Depth convolution that collapses the variable axis to 1 (Sec. 2.4.5).
    Unspecified in paper: BN + PReLU after the convolution.
    """
    def __init__(self, in_channels, out_channels, depth):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=(depth, 1, 1))
        self.bn = nn.BatchNorm3d(out_channels)
        self.prelu = nn.PReLU()

    def forward(self, x):
        return self.prelu(self.bn(self.conv(x)))


class VariableAttention(nn.Module):
    """
    Variable-wise (channel) attention, Fig. 4:
    M_c(F) = sigmoid(MLP(AvgPool(F)) + MLP(MaxPool(F))), with a shared MLP whose
    hidden layer has C / L units.
    Unspecified in paper: reduction ratio L and hidden activation; 16 and ReLU
    are taken from CBAM (Woo et al. 2018).
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )

    def forward(self, x):
        n, c = x.shape[:2]
        avg = self.mlp(x.mean(dim=(2, 3, 4)))
        mx = self.mlp(x.amax(dim=(2, 3, 4)))
        attn = torch.sigmoid(avg + mx).view(n, c, 1, 1, 1)
        return x * attn


class SpatialAttention(nn.Module):
    """
    Spatial-wise attention, Fig. 5:
    M_s(F) = sigmoid(f_NxN([AvgPool(F); MaxPool(F)])), pooling along the channel axis.
    Unspecified in paper: N (7, as in CBAM).
    """
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv3d(2, 1, kernel_size=(1, kernel_size, kernel_size),
                              padding=(0, kernel_size // 2, kernel_size // 2))

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * attn


class MultiscaleDilatedBlock(nn.Module):
    """
    Multiscale 3D dilated convolution block, Fig. 2: three parallel 3 x 3 x 3
    convolutions with dilation 1, 2 and 3 ("same" padding), F filters each,
    concatenated to 3F feature maps.
    Unspecified in paper: BN + PReLU after each convolution.
    """
    def __init__(self, in_channels, filters):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(in_channels, filters, kernel_size=3, dilation=d, padding=d),
                nn.BatchNorm3d(filters),
                nn.PReLU(),
            )
            for d in (1, 2, 3)
        ])

    def forward(self, x):
        return torch.cat([branch(x) for branch in self.branches], dim=1)


class SSTDimensionReduction(nn.Module):
    """
    Group 5 dimension reduction, Fig. 6 (bottom): reduces the 384 x 384 Group 5
    maps to the 32 x 32 grid and keeps the variable axis.
      MaxPool 2 x 2, stride 3            -> 128 x 128 x D x 1
      Conv 3 x 3 x 3, 32 filters, pool 2 ->  64 x  64 x D x 32
      Conv 3 x 3 x 3,  1 filter,  pool 2 ->  32 x  32 x D x 1
    Pooling acts on the horizontal axes only, as the output depth in Fig. 6 equals
    the input depth. Unspecified in paper: BN + PReLU after each convolution.
    """
    def __init__(self):
        super().__init__()
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 3, 3))
        self.conv2 = nn.Sequential(nn.Conv3d(1, 32, kernel_size=3, padding=1), nn.BatchNorm3d(32), nn.PReLU())
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.conv3 = nn.Sequential(nn.Conv3d(32, 1, kernel_size=3, padding=1), nn.BatchNorm3d(1), nn.PReLU())
        self.pool3 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

    def forward(self, x):
        x = self.pool1(x)
        x = self.pool2(self.conv2(x))
        return self.pool3(self.conv3(x))
