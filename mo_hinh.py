"""CNN nhỏ tự thiết kế, khởi tạo ngẫu nhiên (không dùng trọng số có sẵn).

Vào: ảnh cắt 3x128x128. Ra: 2 bản đồ xác suất 64x64, cho chân bên trái ảnh và chân bên phải ảnh.
"""
import torch
import torch.nn as nn

RA = 64    # kích thước bản đồ đầu ra


def khoi(vao, ra):
    return nn.Sequential(nn.Conv2d(vao, ra, 3, padding=1, bias=False), nn.BatchNorm2d(ra), nn.ReLU(True),
                         nn.Conv2d(ra, ra, 3, padding=1, bias=False), nn.BatchNorm2d(ra), nn.ReLU(True))


class FootNet(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = khoi(3, c), khoi(c, 2 * c), khoi(2 * c, 4 * c), khoi(4 * c, 8 * c)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d3, self.d2 = khoi(12 * c, 4 * c), khoi(6 * c, 2 * c)
        self.out = nn.Conv2d(2 * c, 2, 1)

    def forward(self, x):
        a = self.e1(x)                  # 128
        b = self.e2(self.pool(a))       # 64
        d = self.e3(self.pool(b))       # 32
        e = self.e4(self.pool(d))       # 16
        y = self.d3(torch.cat([self.up(e), d], 1))
        y = self.d2(torch.cat([self.up(y), b], 1))
        return self.out(y)              # 2 x 64 x 64, chưa qua softmax


def giai_ma(logit, cua_so=3):
    """Bản đồ -> tọa độ (B, 2, 2) theo pixel ảnh 128 và độ tin cậy (B, 2)."""
    B = logit.shape[0]
    p = logit.flatten(2).softmax(-1)
    dinh = p.argmax(-1)
    cy, cx = dinh // RA, dinh % RA
    r = torch.arange(RA, device=logit.device)
    gan = ((r[None, None, :, None] - cy[..., None, None]).abs() <= cua_so) & \
          ((r[None, None, None, :] - cx[..., None, None]).abs() <= cua_so)
    q = p.view(B, 2, RA, RA) * gan      # trung bình có trọng số quanh đỉnh
    tong = q.sum((2, 3))
    x = (q.sum(2) * r).sum(-1) / tong
    y = (q.sum(3) * r).sum(-1) / tong
    return (torch.stack([x, y], -1) + 0.5) * 2, tong


def chuan_hoa(anh_uint8):
    """(B, 128, 128, 3) uint8 -> tensor đầu vào."""
    return torch.as_tensor(anh_uint8).permute(0, 3, 1, 2).float() / 127.5 - 1
