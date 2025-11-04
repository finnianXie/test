import torch
import cv2
import numpy as np
from torch.nn import functional as F
import os
import time


# 补全位数
def fill(s, length=2):
    if type(s) is not str:
        s = str(s)
    if len(s) < length:
        for i in range(length - len(s)):
            s = '0' + s
    return s


# 获取日期，因为docker里时区不对，一般小时默认加上8
def getdate(hour_dif=8):
    real_date = time.localtime(time.time())
    date = fill(real_date.tm_mon) + fill(real_date.tm_mday) + '-' + \
           fill(real_date.tm_hour + hour_dif) + fill(real_date.tm_min)
    return date


if __name__ == '__main__':
    mask = cv2.imread('./20210607180833.bmp', 0)
    mask = cv2.flip(mask, 1)  # 水平翻转
    t_mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()

    clahe = cv2.createCLAHE(clipLimit=10, tileGridSize=(10, 10))
    im = cv2.imread('./e40_120mm.tiff', 0)
    im = clahe.apply(im)
    _, im = cv2.threshold(im, 200, 255, cv2.THRESH_BINARY)
    gap = [0.2, 0.75]
    cut = im[int(im.shape[0] * gap[0]): int(im.shape[0] * gap[1]), :]
    # cv2.imwrite('./cut.png', cut)
    t_cut = torch.from_numpy(cut).unsqueeze(0).float()

    theta = torch.tensor([
        [1, 0, 0.01],
        [0, 1, 0.01]
    ], dtype=torch.float, requires_grad=True)
    # optimizer = torch.optim.SGD([theta], lr=1e-4, momentum=0.9)
    optimizer = torch.optim.Adam([theta], lr=1e-4)
    criterion = torch.nn.L1Loss()
    path_save = './out/' + getdate()
    if not os.path.exists(path_save):
        os.mkdir(path_save)
    for i in range(10000):
        optimizer.zero_grad()
        grid = F.affine_grid(theta.unsqueeze(0), t_cut.unsqueeze(0).size())
        output = F.grid_sample(t_mask, grid)
        result = output[0].unsqueeze(0).view(1, 1, -1)
        loss = criterion(result, t_cut.view(t_cut.shape[0], -1))
        print(loss.item())
        loss.backward()
        optimizer.step()

        if i % 20 == 0:
            print(i)
            print(theta)
            new_img_torch = output[0].detach().squeeze(0).numpy().astype(np.uint8)
            cv2.imwrite(path_save + '/' + fill(str(i), 4) + '.png', new_img_torch)

        # im_show = cv2.resize(new_img_torch, (int(new_img_torch.shape[1] / 6), int(new_img_torch.shape[0] / 6)))
        # cv2.imshow('im_show', im_show)
        # cv2.waitKey()




