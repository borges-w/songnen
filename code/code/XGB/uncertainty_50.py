import numpy as np
from scipy import stats
from Xgboost_train import *
from xgboost_predict import *
import os


if __name__ == "__main__":
    filen = "E:/松嫩/point/point_SN.csv"
    model_path = r"E:/松嫩/model/pH/XGB/XGB_model_1/"
    out_path  = r"E:/松嫩/model/pH/XGB/"     ##输出路径
    data_path =  r"E:\松嫩\data"     ##栅格数据路径

    cols = ['WD', 'TEMP_MIN', 'TEMP_MAX', 'SoilTemp', 'SoilMoi', 'Slope', 'SI3', 'SI2', 'SI1',
            'SI_T', 'SI', 'SAVI', 'S6', 'S5', 'S3', 'S2', 'S1', 'RVI', 'Roughness', 'PRCP',
            'POP', 'PM2_5', 'NDWI', 'NDVI', 'LU', 'ET', 'FVC', 'Elevation', 'DVI',
            'Delta_T', 'DD', 'CRSI', 'BI', 'Aspect', 'Albedo', 'AI']

    #
    for jj in range(50):
        print('当前在预测:',str(jj+1).zfill(2))
        xgboost_predict_s(model_path,data_path,out_path,cols,jj)
    # 18-25行是训练、预测的内容，因为已经完成了，所以就先注释掉了
    ## 开始计算不确定度
    result_path0 = os.path.join(out_path, 'xgboost_predict_01.tif')
    image, im_proj, im_geotrans = read_image(result_path0)
    h, w = image.shape[0], image.shape[1]
    print(h, w)
    win_nl = int(math.ceil(h / 400))
    win_ns = int(math.ceil(w / 400))
    result = np.zeros((h, w), dtype=np.float32)
    print('滑动窗口次数:', win_nl, '*', win_ns)
    for ii in range(win_nl):
        for jj in range(win_ns):

            xx_indx1 = ii * 400
            yy_indx1 = jj * 400
            xx_indx2 = (ii + 1) * 400
            yy_indx2 = (jj + 1) * 400
            if xx_indx2 > (h - 1):
                xx_indx2 = h - 1
                xx_indx1 = xx_indx2 - 400
            if yy_indx2 > (w - 1):
                yy_indx2 = w - 1
                yy_indx1 = yy_indx2 - 400
            tmp = np.zeros((50, 400, 400), dtype=np.float32)
            print('**', xx_indx1, xx_indx2, yy_indx1, yy_indx2)
            for kk in range(50):
                # print(feature)
                feature_path = f'{out_path}/xgboost_predict_{str(kk + 1).zfill(2)}.tif'
                print(feature_path)
                # 读取图像
                target_shape = (400, 400)
                image, _, _ = read_image(feature_path)
                print('==', xx_indx1, xx_indx2, yy_indx1, yy_indx2)
                image1 = image[xx_indx1:xx_indx2, yy_indx1:yy_indx2]
                tmp[kk, :, :] = image1
            sample_mean = np.mean(tmp, axis=0)
            sample_std = np.std(tmp, axis=0)
            sample_size = tmp.shape[0]
            se = sample_std / np.sqrt(sample_size)
            confidence_level = 0.95
            h1 = stats.t.ppf((1 + confidence_level) / 2., sample_size - 1)
            confidence_interval = (sample_mean - h1 * se, sample_mean + h1 * se)
            une = ((sample_mean + h1 * se) / (sample_mean - h1 * se)) / sample_mean
            result[xx_indx1:xx_indx2, yy_indx1:yy_indx2] = une
    write_img(f'{out_path}/uncertainty.tif', im_proj, im_geotrans, result)

    # for ii in range(win_nl):
    #     for jj in range(win_ns):
    #         xx_indx1 = ii * 400
    #         yy_indx1 = jj * 400
    #         xx_indx2 = (ii + 1) * 400
    #         yy_indx2 = (jj + 1) * 400
    #         if xx_indx2 > (h - 1):
    #             xx_indx2 = h - 1
    #             xx_indx1 = xx_indx2 - 400
    #         if yy_indx2 > (w - 1):
    #             yy_indx2 = w - 1
    #             yy_indx1 = yy_indx2 - 400
    #         tmp = np.zeros((50, 400, 400), dtype=np.float32)
    #         for kk in range(50):
    #             feature_path = f'{out_path}/xgboost_predict_{str(kk + 1).zfill(2)}.tif'
    #             print(feature_path)
    #             image, _, _ = read_image(feature_path)
    #             print('==', xx_indx1, xx_indx2, yy_indx1, yy_indx2)
    #             image1 = image[xx_indx1:xx_indx2, yy_indx1:yy_indx2]
    #             tmp[kk, :, :] = image1
    #
    #         sample_mean = np.mean(tmp, axis=0)
    #         sample_std = np.std(tmp, axis=0)
    #         sample_size = tmp.shape[0]
    #         se = sample_std / np.sqrt(sample_size)
    #         confidence_level = 0.95
    #         h1 = stats.t.ppf((1 + confidence_level) / 2., sample_size - 1)
    #
    #         # 计算置信区间
    #         lower_bound = sample_mean - h1 * se
    #         upper_bound = sample_mean + h1 * se
    #
    #         # 检查是否有任何元素小于等于零
    #         if np.any(lower_bound <= 0):
    #             une = 0  # 或者其他处理方法
    #         else:
    #             une = (upper_bound / lower_bound) / sample_mean
    #
    #         result[xx_indx1:xx_indx2, yy_indx1:yy_indx2] = une
    #
    # write_img(f'{out_path}/uncertainty.tif', im_proj, im_geotrans, result)

